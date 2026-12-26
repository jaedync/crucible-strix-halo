//! Phase 3A/3B integration tests for Inkling 2 Mini (`inkling2_loop`) discovery, plugin resolution,
//! 96 GiB / 128 GiB UMA 1M memory fit, zero-config CLI startup, and live `BatchedEngineBackend` streaming.
#![allow(clippy::result_large_err)]
use crucible_chat::{Dict, Value};
use crucible_server::cli::formats::{
    self, Inkling2Config, INKLING2_ENGINE_NAME, INKLING2_MAX_POSITION_EMBEDDINGS, INKLING2_MODEL_NAME,
};
use crucible_server::cli::hf_hub::HfOptions;
use crucible_server::cli::memory_fit;
use crucible_server::cli::mtp_fetch::MtpFetchOptions;
use crucible_server::cli::native::NativeStartup;
use crucible_server::cli::plugin_link::{self, PluginServeLineLink};
use crucible_server::cli::run;
use crucible_server::cli::startup::Flow;
use crucible_server::cli::uma_fit::{self, CheckpointFootprint, HostMemory, MemoryClass};
use crucible_server::cli::zero_config;
use crucible_server::request::Request;
use crucible_server::sched::backend::{os_environ, EngineConfig, Shared};
use crucible_server::sched::batch_backend::{BatchOptions, BatchedEngineBackend, ReadyCheck};
use crucible_server::sched::lines::CaptureSink;
use crucible_server::traits::Backend;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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

    // The history retains the previous three rows. The MTP RNN stays FP32 for either KV format.
    let fixed_conv: u64 = 48 * (2 * 1024 + 2 * 2304) * 3 * 4;
    let rnn = 2304 * 4;
    assert_eq!(fixed_conv, 3_833_856);

    // The GPU allocator (gpu_state.h) stores target KV as BF16 (2 B/elem = 160 MiB SWA + 32 GiB full at 1M).
    // MTP KV (gpu_mtp_state.h) stays FP32 (4 B/elem = 16 MiB + 8 GiB at 1M).
    let fixed_swa: u64 = 160 * MIB;
    assert_eq!(memory_fit::INKLING2_GPU_KV_ELEM_BYTES, 2);
    assert_eq!(memory_fit::INKLING2_GPU_MTP_KV_ELEM_BYTES, 4);
    assert_eq!(memory_fit::inkling2_stream_bytes(&cfg_no_mtp, 32_768, false), fixed_swa + GIB + fixed_conv);
    assert_eq!(memory_fit::inkling2_stream_bytes(&cfg_no_mtp, 65_536, false), fixed_swa + 2 * GIB + fixed_conv);
    assert_eq!(memory_fit::inkling2_stream_bytes(&cfg_no_mtp, 1_048_576, false), fixed_swa + 32 * GIB + fixed_conv);
    assert_eq!(
        memory_fit::inkling2_stream_bytes(&cfg_mtp, 1_048_576, true),
        fixed_swa + 32 * GIB + fixed_conv + 16 * MIB + 8 * GIB + rnn
    );

    // Uniform widths: FP32 doubles the target KV, and BF16 for both matches state.h.
    assert_eq!(
        memory_fit::inkling2_stream_bytes_with_kv_bytes(&cfg_no_mtp, 1_048_576, false, 4, 4),
        320 * MIB + 64 * GIB + fixed_conv
    );
    assert_eq!(
        memory_fit::inkling2_stream_bytes_with_kv_bytes(&cfg_mtp, 1_048_576, true, 2, 2),
        fixed_swa + 32 * GIB + fixed_conv + 8 * MIB + 4 * GIB + rnn
    );
}

#[test]
fn runtime_moe_fit_matches_inkling_workspace_and_grouped_slot_limit() {
    let dir = scratch("moe-fit");
    write_mini_ckpt(&dir, 1);
    let cfg = formats::inkling2_config(&dir).unwrap();
    let slot = memory_fit::inkling2_stream_bytes(&cfg, 262_144, cfg.has_mtp);
    let host = HostMemory {
        mem_total_kb: Some(125 * KIB_PER_GIB),
        mem_available_kb: None,
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Full128G,
    };
    // PlanInkling2WorkspaceBytes reserves 17 logit rows and up to 16384 phase routes.
    // The launch override still limits the prefill grid: 1024 rows at k=16 and 682 at k=24.
    for (prefill, k, workspace) in [
        (256, 8, 298_910_208_u64),
        (256, 16, 298_910_208),
        (256, 32, 298_910_208),
        (2048, 16, 747_716_096),
        (2048, 24, 632_009_472),
        (0, 16, 747_716_096),
    ] {
        let rows = if prefill == 0 { 2048 } else { prefill }.min(16384 / k);
        let workspace = workspace + if cfg.has_mtp { 112_032_224 + 26_800_896 + rows * 54_272 } else { 0 };
        let argv = [
            "crucible-server",
            dir.to_str().unwrap(),
            "--streams=1",
            "--ctx=262144",
            "--host-reserve-mib=11264",
            "--conversation-cache-mib=0",
            &format!("--prefill={prefill}"),
            &format!("--moe-top-k={k}"),
        ]
        .map(String::from);
        for excess in [0, 1] {
            write_mini_ckpt(&dir, (125 - 11) * GIB - slot - workspace + excess);
            let result =
                zero_config::prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default());
            assert_eq!(result.is_ok(), excess == 0, "prefill={prefill}, k={k}, excess={excess}: {result:?}");
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn uma_fit_and_zero_config_enforce_96g_and_128g_inkling2_budgets() {
    let host_128 = HostMemory {
        mem_total_kb: Some(125 * KIB_PER_GIB),
        mem_available_kb: Some(120 * KIB_PER_GIB),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let host_96 = HostMemory {
        mem_total_kb: Some(93 * KIB_PER_GIB),
        mem_available_kb: Some(88 * KIB_PER_GIB),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Mid96G,
    };
    let fp = CheckpointFootprint {
        mtp_window: 4096,
        weights_bytes: 14 * GIB, // turboderp sc_4.10bpw (~13.3 GiB) + mtp
        ple_bytes: 0,
        head_screen_bytes: 0,
        family: crucible_server::cli::family::FamilyId::Inkling,
        inkling2_config: Some(Inkling2Config::mini(true)),
        muse_glimmer_config: None,
        glm5next_config: None,
        deepseekv41_config: None,
        slot_256k_bytes: 0,
    };

    let d128 = uma_fit::recommend_defaults(&host_128, &fp, false).unwrap();
    assert_eq!(d128.streams, 4);
    assert_eq!(d128.ctx, 262_144);
    assert_eq!(d128.conversation_cache_mib, 9_700);

    // With BF16 target KV (~10.17 GiB/stream at 256K + MTP), 96 GiB UMA selects 4 x 256K.
    let d96 = uma_fit::recommend_defaults(&host_96, &fp, false).unwrap();
    assert_eq!(d96.streams, 4);
    assert_eq!(d96.ctx, 262_144);
    assert_eq!(d96.conversation_cache_mib, 4_096);

    // Tighter 96 GB host (e.g., 37 GiB available) steps down cleanly instead of OOMing.
    let host_96_busy = HostMemory {
        mem_total_kb: Some(93 * KIB_PER_GIB),
        mem_available_kb: Some(37 * KIB_PER_GIB),
        hard_cap_kb: None,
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

    // 1 x 1M BF16 KV with FP32 MTP KV (~40.2 GiB) + 14 GiB weights + reserve and cache: fits 128 GB and 96 GB UMA.
    let argv_1m: Vec<String> =
        ["crucible-server", &ckpt_s, "--streams", "1", "--ctx", "1048576"].iter().map(|s| s.to_string()).collect();
    let ok_128 = zero_config::prepare_serve_with(&argv_1m, None, &host_128, &hf, &mtp).unwrap();
    assert!(!ok_128.set_ple_host);
    let ok_96 = zero_config::prepare_serve_with(&argv_1m, None, &host_96, &hf, &mtp).unwrap();
    let cache_flag = |argv: &[String]| -> i64 {
        let at = argv.iter().position(|a| a == "--conversation-cache-mib").expect("cache flag");
        argv[at + 1].parse().unwrap()
    };
    assert!(cache_flag(&ok_96.argv) <= cache_flag(&ok_128.argv));
    // A tighter host still accepts the chosen slot. Only the default cache gives way.
    let host_1m_only = HostMemory { mem_available_kb: Some(62 * KIB_PER_GIB), ..host_96.clone() };
    let ok_tight = zero_config::prepare_serve_with(&argv_1m, None, &host_1m_only, &hf, &mtp).unwrap();
    assert!(cache_flag(&ok_tight.argv) < 4_096, "{:?}", ok_tight.argv);
    // A busy 96 GB host (41 GiB effective budget) cannot hold 1 x 1M.
    let err_96_1m = zero_config::prepare_serve_with(&argv_1m, None, &host_96_busy, &hf, &mtp).unwrap_err();
    assert!(err_96_1m.contains("UMA memory fit refused"), "unexpected error: {err_96_1m}");

    // H6 regression: explicit oversized --conversation-cache-mib WITHOUT --streams/--ctx must be refused!
    let argv_cache_bypass: Vec<String> =
        ["crucible-server", &ckpt_s, "--conversation-cache-mib", "90000"].iter().map(|s| s.to_string()).collect();
    let err_cache = zero_config::prepare_serve_with(&argv_cache_bypass, None, &host_96, &hf, &mtp).unwrap_err();
    assert!(err_cache.contains("UMA memory fit refused"), "expected cache refusal, got: {err_cache}");

    // M3 regression: explicit --host-reserve-mib is enforced, and --short-streams/--short-ctx are priced accurately.
    let argv_big_reserve: Vec<String> =
        ["crucible-server", &ckpt_s, "--streams", "3", "--ctx", "262144", "--host-reserve-mib", "50000"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    let err_res = zero_config::prepare_serve_with(&argv_big_reserve, None, &host_96, &hf, &mtp).unwrap_err();
    assert!(err_res.contains("UMA memory fit refused"), "expected reserve refusal, got: {err_res}");

    // 4 streams = 2 full (256K) + 2 short (32K) fits on 96 GB UMA.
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

    // R2-M1 companion checks: when --short-ctx is explicit without --ctx on host_96_busy (rec.ctx = 131072 < 262144),
    // cli::run defaults --ctx to 262144. Thus --short-ctx 163840 (> 131072) must fit and pass, and --short-ctx 196608
    // must be priced against 262144 (UMA refusal), NOT falsely rejected as "must be in 1..=131072".
    let argv_r2m1_fits: Vec<String> = [
        "crucible-server",
        &ckpt_s,
        "--streams",
        "2",
        "--short-streams",
        "1",
        "--short-ctx",
        "163840",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    // The default Mini target workspace adds 1.02 GiB, and Inkling keeps conversation_cache_mib = 0.
    // Keep the split-context check on the exact boundary between 163840 (fits) and 196608 (refused).
    let with_workspace = HostMemory { mem_available_kb: Some(36 * KIB_PER_GIB), ..host_96_busy.clone() };
    let r2m1_fit = zero_config::prepare_serve_with(&argv_r2m1_fits, None, &with_workspace, &hf, &mtp);
    assert!(
        r2m1_fit.is_ok(),
        "expected --short-ctx 163840 (> rec.ctx=131072) without --ctx to fit at CTX_DEFAULT=262144, got: {r2m1_fit:?}"
    );
    let argv_r2m1_196k: Vec<String> = [
        "crucible-server",
        &ckpt_s,
        "--streams",
        "2",
        "--short-streams",
        "1",
        "--short-ctx",
        "196608",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let r2m1_196k_err = zero_config::prepare_serve_with(&argv_r2m1_196k, None, &with_workspace, &hf, &mtp).unwrap_err();
    assert!(
        r2m1_196k_err.contains("1 full x 262144 ctx + 1 short x 196608 ctx"),
        "expected --short-ctx 196608 priced against 262144 (not falsely rejected against 131072), got: {r2m1_196k_err}"
    );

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

    // The serial API has no draft checkpoint argument.
    let argv_dflash: Vec<String> =
        ["crucible-server", &ckpt_s, "--serial", "--dflash", &ckpt_s].iter().map(|s| s.to_string()).collect();
    let mut s = NativeStartup::new(argv_dflash);
    assert_eq!(run::main(&mut s), Flow::Exit(2));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ready_check_accepts_inkling2_plugin_batch_v1_ready_event() {
    // H2 regression: verifies exact batch-v1 ready JSON emitted by Inkling2HostServe passes ReadyCheck::validate.
    let ready_json = r#"{"event":"ready","protocol":"batch-v1","family":"inkling2","vocab":40,"context":32,"eos":2,"layers":8,"streams":2,"prefill_rows":128,"slot_contexts":[32,32],"ping":true,"cache_tail":false,"line_bytes":16777216,"model":{"arch":"inkling2_loop","vocab":40,"eos":2,"layers":8,"hidden":32}}"#;
    let ready = crucible_chat::pyjson::loads(ready_json).unwrap();
    let mut cfg = EngineConfig { context: 32, stop_ids: vec![2], ..EngineConfig::default() };
    let mut check = ReadyCheck {
        streams: 2,
        requested_prefill: Some(128),
        expected_contexts: vec![32, 32],
        free_contexts: vec![],
        requested_state_dir: None,
        state_disk: false,
        stage_job: false,
        prefill_rows: None,
        prefill_interleave: false,
        prefill_batch: false,
        prefill_batch_rows: None,
        requested_layout: (2, 32, 0),
        short_streams: 0,
        short_ctx: 0,
        memory_fit: None,
    };
    check.validate(&mut cfg, &ready).unwrap();
    assert_eq!(check.prefill_rows, Some(128));
    assert!(!check.prefill_batch);
    assert_eq!(check.prefill_batch_rows, None);
    assert!(cfg.ping_op);
    assert_eq!(cfg.engine_line_bytes, Some(16_777_216));
}

fn find_inkling2_host_so() -> PathBuf {
    if let Ok(explicit) = std::env::var("CRUCIBLE_INKLING2_HOST_SO") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
    }
    let exe = std::env::current_exe().expect("current_exe");
    let build_dir = exe
        .ancestors()
        .find_map(|p| {
            if p.file_name().and_then(|n| n.to_str()) == Some("build") && p.is_dir() {
                Some(p.to_path_buf())
            } else if p.join("build").is_dir() {
                Some(p.join("build"))
            } else {
                None
            }
        })
        .expect("locate target build dir");
    let mut found: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(&build_dir).expect("read target build dir").flatten() {
        let p = entry.path();
        if p.file_name().and_then(|n| n.to_str()).unwrap_or("").starts_with("crucible-ffi") {
            let direct = p.join("out/libcrucible_inkling2_host.so");
            if direct.is_file() {
                found.push(direct);
            }
            if let Ok(sub) = fs::read_dir(&p) {
                for s in sub.flatten() {
                    let nested = s.path().join("out/libcrucible_inkling2_host.so");
                    if nested.is_file() {
                        found.push(nested);
                    }
                }
            }
        }
    }
    found
        .into_iter()
        .max_by_key(|p| fs::metadata(p).and_then(|m| m.modified()).ok())
        .unwrap_or_else(|| panic!("libcrucible_inkling2_host.so not found under {}", build_dir.display()))
}

fn write_synthetic_tiny_dense_ckpt(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let cfg = r#"{
      "model_type": "inkling2_loop",
      "eos_token_id": 2,
      "text_config": {
        "model_type": "inkling2_loop_text",
        "hidden_size": 32,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 16,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "vocab_size": 48,
        "unpadded_vocab_size": 40,
        "model_max_length": 64,
        "sliding_window_size": 6,
        "sconv_kernel_size": 4,
        "local_layer_ids": [0, 1, 2, 4, 5, 6],
        "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 8}
      }
    }"#;
    fs::write(dir.join("config.json"), cfg).unwrap();

    // Deterministic synthetic BF16/F32 tensors matching kInkling2Tiny (hidden=32, layers=8).
    let mut seed: u32 = 20261208;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = ((seed >> 8) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 0.2
    };
    let mut tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut add_tensor = |dtype: &'static str, name: String, shape: Vec<usize>, const_val: Option<f32>| {
        let n: usize = shape.iter().product();
        let elem = if dtype == "BF16" { 2 } else { 4 };
        let mut bytes = Vec::with_capacity(n * elem);
        for _ in 0..n {
            let f = const_val.unwrap_or_else(&mut next_f);
            if dtype == "BF16" {
                let bits = (f.to_bits() >> 16) as u16;
                bytes.extend_from_slice(&bits.to_le_bytes());
            } else {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        tensors.insert(name, (dtype, shape, bytes));
    };

    let d = 32usize;
    let qd = 32usize;
    let kvd = 16usize;
    let rd = 16usize;
    let sck = 4usize;
    let e = 4usize;
    let inter = 16usize;
    let r = 8usize;

    add_tensor("BF16", "model.llm.embed.weight".into(), vec![48, d], None);
    add_tensor("BF16", "model.llm.embed_norm.weight".into(), vec![d], Some(1.0));
    add_tensor("BF16", "model.llm.norm.weight".into(), vec![d], Some(1.0));
    add_tensor("BF16", "model.llm.unembed.weight".into(), vec![40, d], None);
    add_tensor("BF16", "model.llm.attn_res.output_query".into(), vec![d], Some(0.05));
    add_tensor("BF16", "model.llm.middle_cycle_cross_pass_queries".into(), vec![8, d], Some(0.05));
    add_tensor("BF16", "model.llm.middle_cycle_cross_pass_kv_queries".into(), vec![8, d], Some(0.05));

    for l in 0..8usize {
        let p = format!("model.llm.layers.{l}.");
        let is_full = l % 2 == 1;
        let is_loop = (2..6).contains(&l);
        let rel_ext = if is_full { 8 } else { 6 };
        add_tensor("BF16", format!("model.llm.attn_res.mlp_queries.{l}"), vec![d], Some(0.05));
        if l > 0 {
            let qn = format!("model.llm.attn_res.attn_queries.{}", l - 1);
            if is_full {
                add_tensor("BF16", qn, vec![3, d], Some(0.05));
            } else {
                add_tensor("BF16", qn, vec![d], Some(0.05));
            }
        }
        add_tensor("BF16", format!("{p}attn.wq_du.weight"), vec![qd, d], None);
        add_tensor("BF16", format!("{p}attn.wk_dv.weight"), vec![kvd, d], None);
        add_tensor("BF16", format!("{p}attn.wv_dv.weight"), vec![kvd, d], None);
        add_tensor("BF16", format!("{p}attn.wo_ud.weight"), vec![d, qd], None);
        add_tensor("BF16", format!("{p}attn.gate_attn.weight"), vec![qd, d], None);
        add_tensor("BF16", format!("{p}attn.wr_du.weight"), vec![rd, d], None);
        add_tensor("BF16", format!("{p}attn.attn_sink_proj.weight"), vec![4, d], None);
        add_tensor("BF16", format!("{p}attn.q_l2_clip.scale"), vec![4, 8], Some(1.0));
        add_tensor("BF16", format!("{p}attn.rel_l2_clip.scale"), vec![4, 4], Some(1.0));
        add_tensor("BF16", format!("{p}attn.rel_logits_proj.proj"), vec![4, rel_ext], None);
        if is_full {
            add_tensor("BF16", format!("{p}attn.k_sconv.static_w"), vec![sck, kvd], Some(0.1));
            add_tensor("BF16", format!("{p}attn.k_sconv.weight_proj"), vec![2 * sck, d], Some(0.0));
            add_tensor("BF16", format!("{p}attn.v_sconv.static_w"), vec![sck, kvd], Some(0.1));
            add_tensor("BF16", format!("{p}attn.v_sconv.weight_proj"), vec![2 * sck, d], Some(0.0));
            add_tensor("BF16", format!("{p}q_input_norm.weight"), vec![d], Some(1.0));
            add_tensor("BF16", format!("{p}k_input_norm.weight"), vec![d], Some(1.0));
            add_tensor("BF16", format!("{p}v_input_norm.weight"), vec![d], Some(1.0));
        } else {
            add_tensor("BF16", format!("{p}attn.k_sconv.weight"), vec![kvd, 1, sck], Some(0.1));
            add_tensor("BF16", format!("{p}attn.v_sconv.weight"), vec![kvd, 1, sck], Some(0.1));
            add_tensor("BF16", format!("{p}attn_norm.weight"), vec![d], Some(1.0));
        }
        add_tensor("BF16", format!("{p}attn_sconv.weight"), vec![d, 1, sck], Some(0.1));
        add_tensor("BF16", format!("{p}mlp_norm.weight"), vec![d], Some(1.0));
        add_tensor("BF16", format!("{p}mlp_sconv.weight"), vec![d, 1, sck], Some(0.1));
        add_tensor("BF16", format!("{p}mlp.gate.weight"), vec![e, d], None);
        add_tensor("BF16", format!("{p}mlp.gate.bias"), vec![e], Some(0.0));
        add_tensor("BF16", format!("{p}mlp.experts.w13_weight"), vec![e, 2 * inter, d], None);
        add_tensor("BF16", format!("{p}mlp.experts.w2_weight"), vec![e, d, inter], None);
        if is_loop {
            for c in ["attn", "k", "v", "mlp"] {
                add_tensor("BF16", format!("{p}controllers.{c}.down_weight"), vec![r, 2 * d], Some(0.0));
                add_tensor("BF16", format!("{p}controllers.{c}.gain_weight"), vec![d, r], Some(0.0));
                add_tensor("BF16", format!("{p}controllers.{c}.forget_weight"), vec![d, r], Some(0.0));
            }
        }
    }

    let mut hdr = String::from("{");
    let mut wmap = String::from("{\"weight_map\":{");
    let mut off = 0usize;
    for (idx, (name, (dtype, shape, bytes))) in tensors.iter().enumerate() {
        if idx > 0 {
            hdr.push(',');
            wmap.push(',');
        }
        let end = off + bytes.len();
        let shape_s: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
        hdr.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
            shape_s.join(",")
        ));
        wmap.push_str(&format!("\"{name}\":\"model.safetensors\""));
        off = end;
    }
    hdr.push('}');
    wmap.push_str("}}");

    let mut sf = Vec::with_capacity(8 + hdr.len() + off);
    sf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    sf.extend_from_slice(hdr.as_bytes());
    for (_, _, bytes) in tensors.values() {
        sf.extend_from_slice(bytes);
    }
    fs::write(dir.join("model.safetensors"), sf).unwrap();
    fs::write(dir.join("model.safetensors.index.json"), wmap).unwrap();
}

#[test]
fn live_batched_engine_backend_streams_tokens_through_inkling2_host_plugin() {
    let dir = scratch("live-stream");
    write_synthetic_tiny_dense_ckpt(&dir);
    let so = find_inkling2_host_so();

    let mut opts = BatchOptions {
        executable: so.to_string_lossy().into_owned(),
        checkpoint: dir.to_string_lossy().into_owned(),
        context: 32,
        streams: 2,
        short_streams: 1,
        short_ctx: 16,
        prefill: Some(16),
        conversation_cache_mib: 64,
        sink: Some(Arc::new(CaptureSink::default())),
        environ: Some(os_environ()),
        ..BatchOptions::default()
    };
    opts.lookup = 0;

    let so_start = so.clone();
    let backend = BatchedEngineBackend::start_with_link(opts, move |argv, _env, shared: Arc<Shared>| {
        Ok(PluginServeLineLink::start(&so_start, Some("inkling2"), argv, shared)?)
    })
    .expect("start BatchedEngineBackend over libcrucible_inkling2_host.so");

    // Submit two concurrent requests: a short-slot greedy turn (need=6 <= 16) and a full-slot sampled turn (need=20 > 16).
    let mut req_greedy = Request::new("completions", "inkling2", 4, 0);
    req_greedy.temperature = 0.0;
    let mut req_sampled = Request::new("completions", "inkling2", 4, 0);
    req_sampled.temperature = 0.9;
    req_sampled.top_k = 8;
    req_sampled.top_p = 0.9;
    req_sampled.min_p = 0.05;
    req_sampled.seed = 2026;
    req_sampled.repetition_penalty = 1.2;
    let short_prompt = [3i64, 5, 7];
    let long_prompt: Vec<i64> = (0..17).map(|i| (i % 30) + 3).collect();

    let job_a = backend.submit(&short_prompt, &req_greedy, &Dict::new()).expect("submit greedy");
    let job_b = backend.submit(&long_prompt, &req_sampled, &Dict::new()).expect("submit sampled");

    let val_i64 = |v: Option<&Value>| -> Option<i64> {
        match v {
            Some(Value::Int(i)) => Some(*i),
            _ => None,
        }
    };
    let collect = |job: &crucible_server::traits::JobRef| -> (Vec<i64>, Value) {
        let mut toks = Vec::new();
        loop {
            let ev = job.next_event(15.0).expect("stream next_event").expect("stream event");
            match ev.get("event").and_then(Value::as_str) {
                Some("token") => toks.push(val_i64(ev.get("id")).expect("token id")),
                Some("done") => return (toks, ev),
                other => panic!("unexpected stream event {other:?}: {ev:?}"),
            }
        }
    };

    let (toks_a, done_a) = collect(&job_a);
    let (toks_b, done_b) = collect(&job_b);

    assert!(!toks_a.is_empty() && toks_a.len() <= 4, "toks_a={toks_a:?}");
    assert!(!toks_b.is_empty() && toks_b.len() <= 4, "toks_b={toks_b:?}");
    assert_eq!(val_i64(done_a.get("slot_context")), Some(16));
    assert_eq!(val_i64(done_b.get("slot_context")), Some(32));
    assert_eq!(val_i64(done_a.get("prompt_tokens")), Some(3));
    assert_eq!(val_i64(done_b.get("prompt_tokens")), Some(17));

    // Re-run sampled request with identical seed and verify bit-exact deterministic token match.
    let job_b2 = backend.submit(&long_prompt, &req_sampled, &Dict::new()).expect("submit sampled repeat");
    let (toks_b2, _) = collect(&job_b2);
    assert_eq!(toks_b, toks_b2, "keyed sampling must be deterministic across repeated runs");

    // Turn 2 repeats turn 1 and its reply. The last reply token has no KV row yet, so the snapshot ends before it.
    let mut turn2 = long_prompt.clone();
    turn2.extend(&toks_b);
    turn2.extend([11, 12]);
    let job_c = backend.submit(&turn2, &req_sampled, &Dict::new()).expect("submit turn 2");
    let (toks_c, done_c) = collect(&job_c);
    let stored = (long_prompt.len() + toks_b.len() - 1) as i64;
    assert_eq!(val_i64(done_c.get("cached_tokens")), Some(stored), "{done_c:?}");

    // The same turn without the cache gives the same tokens.
    let mut req_cold = req_sampled.clone();
    req_cold.cache_control = "bypass".into();
    let (toks_cold, done_cold) = collect(&backend.submit(&turn2, &req_cold, &Dict::new()).expect("submit cold turn 2"));
    assert_eq!(val_i64(done_cold.get("cached_tokens")), Some(0), "{done_cold:?}");
    assert_eq!(toks_c, toks_cold);

    backend.close().expect("close Inkling 2 backend");
    let _ = fs::remove_dir_all(&dir);
}
