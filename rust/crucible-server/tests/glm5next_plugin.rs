//! Phase 1A integration tests for GLM-5.3-Flash (`glm5_next` / `Glm5NextForConditionalGeneration`):
//! config parsing & fail-closed validation, plugin discovery, 128 GB UMA tight-headroom slot fit
//! (101.3 GiB weights + 1..4 slots at 256K..524K), zero-config startup, and live `dlopen` of
//! `libcrucible_glm5next_host.so` through `PluginServeLineLink`.
#![allow(clippy::result_large_err)]
use crucible_chat::Value;
use crucible_server::cli::formats::{
    self, Glm5NextConfig, GLM5NEXT_ENGINE_NAME, GLM5NEXT_MAX_POSITION_EMBEDDINGS, GLM5NEXT_MODEL_NAME,
};
use crucible_server::cli::hf_hub::HfOptions;
use crucible_server::cli::memory_fit;
use crucible_server::cli::mtp_fetch::MtpFetchOptions;
use crucible_server::cli::plugin_link::{self, PluginServeLineLink};
use crucible_server::cli::uma_fit::{self, CheckpointFootprint, HostMemory, MemoryClass};
use crucible_server::cli::zero_config;
use crucible_server::dict;
use crucible_server::pyval::ints;
use crucible_server::sched::backend::{family_stop_ids, EngineConfig, Shared};
use crucible_server::sched::batch::Batch;
use crucible_server::sched::batch_backend::{BatchOptions, BatchedEngineBackend, ReadyCheck};
use crucible_server::sched::clock::FakeClock;
use crucible_server::sched::clock::SystemClock;
use crucible_server::sched::job::{JobParts, SchedJob};
use crucible_server::sched::lines::{int_of, CaptureSink};
use crucible_server::sched::link::EngineLink;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const KIB_PER_GIB: u64 = 1024 * 1024;
const GIB: u64 = 1 << 30;

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("crucible-glm5next-p1a-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn glm53_flash_config_json() -> &'static str {
    r#"{
      "architectures": ["Glm5NextForConditionalGeneration"],
      "model_type": "glm5_next",
      "image_token_id": 154854,
      "video_token_id": 154855,
      "image_start_token_id": 154830,
      "image_end_token_id": 154831,
      "video_start_token_id": 154832,
      "video_end_token_id": 154833,
      "text_config": {
        "model_type": "glm5_next_text",
        "eos_token_id": [154820, 154827, 154829],
        "pad_token_id": 154820,
        "first_k_dense_replace": 3,
        "hc_eps": 1e-06,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "index_head_dim": 128,
        "index_kpool": 4,
        "index_kpool_always_select_tail": true,
        "index_kpool_compress": true,
        "index_n_heads": 32,
        "index_topk": 2048,
        "index_share_for_mtp_iteration": true,
        "indexer_rope_interleave": true,
        "intermediate_size": 12288,
        "kv_lora_rank": 512,
        "linear_attn_config": {
          "num_heads": 64,
          "gate_lower_bound": -5.0,
          "head_dim": 128,
          "short_conv_kernel_size": 4
        },
        "max_position_embeddings": 1048576,
        "mhc": true,
        "mla_use_nope": true,
        "moe_intermediate_size": 2048,
        "n_group": 1,
        "n_routed_experts": 288,
        "n_shared_experts": 1,
        "norm_topk_prob": true,
        "num_attention_heads": 64,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 45,
        "num_key_value_heads": 64,
        "num_nextn_predict_layers": 1,
        "q_lora_rank": 1536,
        "qk_head_dim": 256,
        "qk_nope_head_dim": 256,
        "qk_rope_head_dim": 0,
        "rms_norm_eps": 1e-05,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "swiglu_limit": 10.0,
        "topk_group": 1,
        "topk_method": "noaux_tc",
        "v_head_dim": 256,
        "vocab_size": 154880
      },
      "vision_config": {
        "attention_bias": true,
        "depth": 24,
        "hidden_act": "silu",
        "hidden_size": 1024,
        "image_size": 448,
        "in_channels": 3,
        "intermediate_size": 4096,
        "model_type": "glm5_next_vision",
        "num_heads": 16,
        "out_hidden_size": 4096,
        "patch_size": 14,
        "projection_intermediate_size": 10240,
        "rms_norm_eps": 1e-05,
        "spatial_merge_size": 2,
        "swiglu_limit": 10.0,
        "temporal_patch_size": 2
      }
    }"#
}

fn write_glm53_ckpt(dir: &Path, weights_bytes: u64) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), glm53_flash_config_json()).unwrap();
    if weights_bytes > 0 {
        let index = format!(
            r#"{{"metadata":{{"total_size":{weights_bytes}}},"weight_map":{{"model.embed_tokens.weight":"missing.safetensors","model.visual.patch_embed.proj.weight":"missing.safetensors"}}}}"#
        );
        fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    }
}

#[test]
fn formats_detects_and_validates_glm5next_config() {
    let dir = scratch("formats");
    write_glm53_ckpt(&dir, 0);
    assert!(formats::is_glm5next(&dir));
    assert!(!formats::is_inkling2(&dir));
    assert!(!formats::is_qwen4(&dir));
    assert!(!formats::is_hy4(&dir));
    assert_eq!(crucible_chat::template::model_family(&dir), "glm5next");
    assert_eq!(family_stop_ids(&dir), vec![154_820, 154_827, 154_829]);

    let cfg = formats::glm5next_config(&dir).unwrap();
    assert_eq!(cfg, Glm5NextConfig::flash_53(true));
    assert_eq!(cfg.num_kda_layers, 34);
    assert_eq!(cfg.num_mla_layers, 11);
    assert_eq!(cfg.max_position_embeddings, GLM5NEXT_MAX_POSITION_EMBEDDINGS);
    assert!(cfg.vision.is_some());

    // Fail-closed rejections (including review H2 + M5 parity gaps vs C++ config.h).
    for bad in [
        r#"{"model_type":"glm5_next","text_config":{"max_position_embeddings":2000000}}"#,
        r#"{"model_type":"glm5_next","text_config":{"mla_use_nope":true,"qk_rope_head_dim":64,"qk_head_dim":320}}"#,
        r#"{"model_type":"glm5_next","text_config":{"mla_use_nope":false,"qk_nope_head_dim":192,"qk_rope_head_dim":64,"qk_head_dim":256}}"#,
        r#"{"model_type":"glm5_next","text_config":{"mhc":false,"hc_mult":4}}"#,
        r#"{"model_type":"glm5_next","text_config":{"scoring_func":"softmax"}}"#,
        r#"{"model_type":"glm5_next","text_config":{"scoring_func":123}}"#,
        r#"{"model_type":"glm5_next","text_config":{"topk_method":"greedy"}}"#,
        r#"{"model_type":"glm5_next","text_config":{"topk_method":false}}"#,
        r#"{"model_type":"glm5_next","text_config":{"hidden_act":"gelu"}}"#,
        r#"{"model_type":"glm5_next","text_config":{"hidden_act":42}}"#,
        r#"{"model_type":"glm5_next","text_config":{"layer_types":["linear_attention"]}}"#,
        r#"{"model_type":"glm5_next","text_config":{"indexer_types":["full"]}}"#,
        r#"{"model_type":"glm5_next","text_config":{"num_hidden_layers":2,"first_k_dense_replace":1,"layer_types":["linear_attention","deepseek_sparse_attention"],"indexer_types":["full","sliding"]}}"#,
        r#"{"model_type":"glm5_next","text_config":{"num_hidden_layers":2,"first_k_dense_replace":1,"layer_types":["linear_attention","deepseek_sparse_attention"],"mlp_layer_types":["sparse","dense"]}}"#,
        r#"{"model_type":"glm5_next","text_config":{"num_hidden_layers":2,"first_k_dense_replace":1,"layer_types":["linear_attention","deepseek_sparse_attention"],"linear_attn_config":{"kda_layers":[1],"full_attn_layers":[0]}}}"#,
        r#"{"model_type":"glm5_next","text_config":{"index_topk":2050,"index_kpool":4}}"#,
        r#"{"model_type":"glm5_next","vision_config":{"out_hidden_size":2048}}"#,
        r#"{"model_type":"glm5_next","vision_config":{"model_type":123}}"#,
        r#"{"model_type":"glm5_next","vision_config":{"hidden_size":192,"num_heads":32,"out_hidden_size":4096}}"#,
        r#"{"model_type":"glm5_next","quantization_config":{"quant_method":"awq"}}"#,
        r#"{"model_type":"glm5_next","quantization_config":{"quant_method":"exl3","codebook":"bad"}}"#,
        r#"{"model_type":"qwen4_moe"}"#,
    ] {
        let d = scratch("bad");
        fs::write(d.join("config.json"), bad).unwrap();
        assert!(formats::glm5next_config(&d).is_err(), "expected failure for {bad}");
        let _ = fs::remove_dir_all(&d);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn plugin_link_discovers_glm5next_plugin_for_default_engine_target() {
    let root = scratch("plugin");
    let ckpt = root.join("ckpt");
    let plug_dir = root.join("plugins");
    write_glm53_ckpt(&ckpt, 0);
    fs::create_dir_all(&plug_dir).unwrap();
    let so = plug_dir.join("libcrucible_glm5next.so");
    fs::write(&so, b"").unwrap();

    assert_eq!(plugin_link::checkpoint_family(&ckpt), "glm5next");
    let default_bin = root.join("build/engine").join(GLM5NEXT_ENGINE_NAME);
    assert!(plugin_link::is_default_engine_target(default_bin.to_str().unwrap(), &root));
    assert_eq!(GLM5NEXT_MODEL_NAME, "glm-5.3-flash");

    let resolved = plugin_link::resolve_plugin(
        default_bin.to_str().unwrap(),
        &ckpt,
        &root,
        Some(plug_dir.to_str().unwrap()),
        None,
        false,
    )
    .unwrap();
    assert_eq!(resolved, Some((so, false)));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn glm_workspace_uses_the_largest_indexed_decay_or_gate_projection() {
    let root = scratch("kda-rank");
    write_glm53_ckpt(&root, 0);
    let mut index = Vec::new();
    for (layer, kind, rank) in [(0, "f", 128), (1, "g", 384), (2, "f", 256)] {
        let name = format!("model.language_model.layers.{layer}.self_attn.{kind}_a_proj.weight");
        let file = format!("weights-{layer}.safetensors");
        index.push(format!(r#""{name}":"{file}""#));
        let header = format!(r#"{{"{name}":{{"shape":[{rank},4096]}}}}"#);
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend_from_slice(header.as_bytes());
        fs::write(root.join(file), data).unwrap();
    }
    fs::write(root.join("model.safetensors.index.json"), format!(r#"{{"weight_map":{{{}}}}}"#, index.join(",")))
        .unwrap();
    let fp = uma_fit::measure_checkpoint(&root);
    assert_eq!(fp.glm5next_config.unwrap().max_kda_rank, 384);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn runtime_moe_fit_matches_the_device_chunk_cap() {
    // Glm5NextWorkspaceLayout reserves up to 32 experts per row for every launch override.
    let run = memory_fit::GlmRun::default();
    let table = if run.exact || !run.head_screen { 0 } else { 178_421_760 };
    // 4 fixed O(1) slots + 5 overflow/stage pages + 8 pooled segments (256K floor).
    let checkpoint_peak = (512 << 20) + 81_391_616_u64;
    let fixed = 4 * 81_391_616_u64 + 5 * 441_344_u64 + 8 * 225_968_128_u64 + table + checkpoint_peak;
    let host = HostMemory {
        mem_total_kb: Some(125 * KIB_PER_GIB),
        mem_available_kb: None,
        hard_cap_kb: None,
        kfd_gfx: vec![],
        class: MemoryClass::Full128G,
    };
    let dir = scratch("moe-fit");
    for (prefill, k) in [(2048, 16), (2048, 8), (2048, 4), (4096, 16), (4096, 24), (4096, 32)] {
        let workspace = match (prefill, run.exact) {
            (2048, false) => 3_184_981_760,
            (2048, true) => 3_319_199_488,
            (_, false) => 4_921_775_872,
            (_, true) => 5_190_211_328,
        };
        let argv = [
            "crucible-server",
            dir.to_str().unwrap(),
            "--streams=4",
            "--ctx=262144",
            "--mtp-window=0",
            "--host-reserve-mib=11264",
            "--conversation-cache-mib=0",
            &format!("--prefill={prefill}"),
            &format!("--moe-top-k={k}"),
        ]
        .map(String::from);
        for excess in [0, 1] {
            write_glm53_ckpt(&dir, (125 - 11) * GIB - fixed - workspace + excess);
            let result =
                zero_config::prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default());
            assert_eq!(result.is_ok(), excess == 0, "prefill={prefill}, k={k}, excess={excess}: {result:?}");
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn uma_fit_respects_the_available_budget_grid_and_mtp_mode() {
    let cfg = Glm5NextConfig::flash_53(true);
    let weights_101_3g = (101.3 * (GIB as f64)) as u64;
    let slot_256k = memory_fit::glm5next_stream_bytes(&cfg, 262_144, true);
    let slot_524k = memory_fit::glm5next_stream_bytes(&cfg, 524_288, true);

    // Exact match to C++ ComputeGlm5NextDeviceStateAllocBytes (~1.76 GiB at 256K, ~3.44 GiB at 524K).
    assert!(slot_256k > (1.7 * GIB as f64) as u64 && slot_256k < (1.85 * GIB as f64) as u64);
    assert!(slot_524k > (3.35 * GIB as f64) as u64 && slot_524k < (3.55 * GIB as f64) as u64);

    let host_128 = HostMemory {
        mem_total_kb: Some(125 * KIB_PER_GIB),
        mem_available_kb: Some(125 * KIB_PER_GIB),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let budget_128 = uma_fit::glm5next_budget_bytes(&host_128).unwrap();
    let reserve_11g = 11_264 * (1u64 << 20);
    // The shared vision panels leave room for eight streams at 524K, but not the 32-segment floor at 1M.
    assert!(
        memory_fit::glm5next_fits_uma(budget_128, weights_101_3g, reserve_11g, &cfg, 4, 262_144, 2048, true).is_ok()
    );
    assert!(
        memory_fit::glm5next_fits_uma(budget_128, weights_101_3g, reserve_11g, &cfg, 8, 262_144, 2048, true).is_ok()
    );
    assert!(
        memory_fit::glm5next_fits_uma(budget_128, weights_101_3g, reserve_11g, &cfg, 2, 524_288, 2048, true).is_ok()
    );
    assert!(
        memory_fit::glm5next_fits_uma(budget_128, weights_101_3g, reserve_11g, &cfg, 1, 1_048_576, 2048, true).is_err()
    );
    assert!(
        memory_fit::glm5next_fits_uma(budget_128, weights_101_3g, reserve_11g, &cfg, 8, 524_288, 2048, true).is_ok()
    );

    let fp = CheckpointFootprint {
        mtp_window: 4096,
        weights_bytes: weights_101_3g,
        ple_bytes: 0,
        head_screen_bytes: 0,
        family: crucible_server::cli::family::FamilyId::Glm,
        inkling2_config: None,
        muse_glimmer_config: None,
        glm5next_config: Some(cfg),
        deepseekv41_config: None,
        slot_256k_bytes: slot_256k,
    };
    let rec = uma_fit::recommend_defaults(&host_128, &fp, false).unwrap();
    assert_eq!(rec.streams, 8);
    assert_eq!(rec.ctx, 262_144);
    assert_eq!(rec.conversation_cache_mib, 2048);
    let tighter = HostMemory { mem_available_kb: Some(122 * KIB_PER_GIB), ..host_128.clone() };
    assert_eq!(uma_fit::glm5next_budget_bytes(&tighter), Some(122 * GIB));
    let reduced = uma_fit::recommend_defaults(&tighter, &fp, false).unwrap();
    // At 122 GiB, four streams keep the full cache.
    assert_eq!(reduced.ctx, 262_144);
    assert_eq!(reduced.streams, 4);
    assert_eq!(reduced.conversation_cache_mib, 2048);

    // Explicit and inferred layouts must use the same grid and reserve.
    let ckpt = scratch("zcfg");
    write_glm53_ckpt(&ckpt, weights_101_3g);
    let ckpt_s = ckpt.to_string_lossy().into_owned();
    let hf = HfOptions { offline: true, ..HfOptions::default() };
    let mtp = MtpFetchOptions { offline: true, ..MtpFetchOptions::default() };
    let argv_ok: Vec<String> = ["crucible-server", &ckpt_s, "--streams", "2", "--ctx", "524288"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let prepared = zero_config::prepare_serve_with(&argv_ok, None, &host_128, &hf, &mtp).unwrap();
    assert!(prepared.argv.windows(2).any(|p| p == ["--mtp-window", "4096"]));
    let mut disabled = argv_ok.clone();
    disabled.push("--mtp-window=0".into());
    let prepared = zero_config::prepare_serve_with(&disabled, None, &host_128, &hf, &mtp).unwrap();
    assert_eq!(prepared.argv.iter().filter(|a| a.starts_with("--mtp-window")).count(), 1);
    assert!(prepared.argv.contains(&"--mtp-window=0".to_string()));

    let prepare = |flags: &[&str]| {
        let args =
            ["crucible-server", &ckpt_s].into_iter().chain(flags.iter().copied()).map(String::from).collect::<Vec<_>>();
        zero_config::prepare_serve_with(&args, None, &host_128, &hf, &mtp)
    };
    // A legacy request count must not enlarge the eight-row engine workspace or change the pool floor.
    for hint in ["--streams=9", "--streams=17", "--streams=65536"] {
        let plan = prepare(&[hint, "--kv-min-segments=22", "--vision"]).unwrap();
        assert!(plan.argv.windows(2).any(|w| w == ["--streams", "4"]), "{:?}", plan.argv);
        assert!(!plan.notes.join(" ").contains("--streams"), "{:?}", plan.notes);
        assert!(prepare(&[hint, "--kv-min-segments=256", "--vision"]).is_err());
    }
    // At 22 segments, eight streams fit with a 1,024 MiB cache or four with 2,048 MiB.
    let fixed = prepare(&["--kv-min-segments=22", "--streams=8", "--vision"]).unwrap();
    assert!(fixed.argv.windows(2).any(|p| p == ["--conversation-cache-mib", "1024"]), "{:?}", fixed.argv);
    // Even at zero, the plugin keeps 512 MiB of checkpoints. Up to 25 segments fit with vision.
    assert!(prepare(&["--kv-min-segments=26", "--streams=8", "--memory-reserve-gib=11", "--vision"]).is_err());
    let uncached = prepare(&["--kv-min-segments=25", "--streams=8", "--memory-reserve-gib=11", "--vision"]).unwrap();
    assert!(uncached.argv.windows(2).any(|p| p == ["--conversation-cache-mib", "0"]));
    // GLM batch mode uses the paged KV pool, so replay/state-dir/reserve flags step to 0 MiB cache
    // and keep vision active instead of degrading to --no-vision.
    for paged_flag in [
        "--session-replay=1", "--extend-tool-tails=1", "--cache-idle-minutes=10", "--cache-probation=1",
        "--state-dir=states", "--host-reserve-mib=11264",
    ] {
        let paged = prepare(&["--kv-min-segments=25", "--streams=8", "--memory-reserve-gib=11", paged_flag]).unwrap();
        assert!(!paged.argv.iter().any(|a| a == "--no-vision"), "{paged_flag}: {:?}", paged.argv);
        assert!(paged.argv.windows(2).any(|p| p == ["--conversation-cache-mib", "0"]), "{paged_flag}: {:?}", paged.argv);
    }
    // An explicit --conversation-cache-mib=2048 cannot step down, so auto-fit degrades vision instead.
    let pinned_cache = prepare(&["--kv-min-segments=22", "--streams=8", "--memory-reserve-gib=11", "--conversation-cache-mib=2048"]).unwrap();
    assert!(pinned_cache.argv.iter().any(|a| a == "--no-vision"), "{:?}", pinned_cache.argv);
    let floored = prepare(&["--kv-min-segments=22"]).unwrap();
    assert!(!floored.argv.iter().any(|a| a == "--no-vision"), "{:?}", floored.argv);
    for pair in [["--streams", "4"], ["--conversation-cache-mib", "2048"]] {
        assert!(floored.argv.windows(2).any(|p| p == pair), "{:?}", floored.argv);
    }
    assert!(prepare(&["--kv-min-segments=22", "--streams=8", "--conversation-cache-mib=2048", "--vision"]).is_err());
    // At 1M, a fixed 1,024 MiB cache and four streams fit only without vision.
    assert!(prepare(&["--streams", "8", "--ctx", "1048576", "--conversation-cache-mib", "4096"]).is_err());
    assert!(prepare(&["--streams=4", "--ctx=1048576", "--conversation-cache-mib=1024", "--vision"]).is_err());
    let degraded = prepare(&["--streams=4", "--ctx=1048576", "--conversation-cache-mib=1024"]).unwrap();
    assert!(degraded.argv.iter().any(|a| a == "--no-vision"), "{:?}", degraded.argv);
    assert!(degraded.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE), "{:?}", degraded.notes);
    let silent_off = prepare(&["--streams=4", "--ctx=1048576", "--conversation-cache-mib=1024", "--no-vision"]).unwrap();
    assert!(!silent_off.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE), "{:?}", silent_off.notes);
    let auto_on = prepare(&["--streams=2", "--ctx=262144"]).unwrap();
    assert!(!auto_on.argv.iter().any(|a| a == "--no-vision"), "{:?}", auto_on.argv);
    assert!(!auto_on.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE), "{:?}", auto_on.notes);
    assert!(prepare(&["--streams=2", "--ctx=262144", "--vision"]).is_ok());
    assert!(prepare(&["--streams=4", "--ctx=262144", "--prefill=2048"]).is_ok());
    assert!(prepare(&["--streams=4", "--ctx=262144", "--prefill=2048", "--host-reserve-mib=10240"]).is_ok());
    assert!(prepare(&["--streams=4", "--ctx=262144", "--prefill=2048", "--host-reserve-mib=19456"]).is_err());
    assert!(prepare(&["--streams=4", "--ctx=262144", "--prefill", "4096", "--mtp-window", "0"]).is_ok());
    let tiny = HostMemory { mem_available_kb: Some(100 * KIB_PER_GIB), ..host_128.clone() };
    let implicit = vec!["crucible-server".to_string(), ckpt_s.clone()];
    assert!(zero_config::prepare_serve_with(&implicit, None, &tiny, &hf, &mtp).is_err());

    let argv_oom: Vec<String> = [
        "crucible-server",
        &ckpt_s,
        "--streams",
        "8",
        "--ctx",
        "1048576",
        "--conversation-cache-mib",
        "4096",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let err = zero_config::prepare_serve_with(&argv_oom, None, &host_128, &hf, &mtp).unwrap_err();
    assert!(err.contains("GLM-5.3-Flash UMA memory fit refused"), "unexpected error: {err}");

    // Review L8 regression: --short-streams == --streams and --short-ctx == --ctx must fail closed (strict <).
    let argv_eq_streams: Vec<String> = [
        "crucible-server",
        &ckpt_s,
        "--streams",
        "2",
        "--ctx",
        "262144",
        "--short-streams",
        "2",
        "--short-ctx",
        "65536",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert!(zero_config::prepare_serve_with(&argv_eq_streams, None, &host_128, &hf, &mtp).is_err());

    let argv_eq_ctx: Vec<String> = [
        "crucible-server",
        &ckpt_s,
        "--streams",
        "2",
        "--ctx",
        "262144",
        "--short-streams",
        "1",
        "--short-ctx",
        "262144",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert!(zero_config::prepare_serve_with(&argv_eq_ctx, None, &host_128, &hf, &mtp).is_err());

    let _ = fs::remove_dir_all(&ckpt);
}

fn find_glm5next_host_so() -> PathBuf {
    if let Ok(explicit) = std::env::var("CRUCIBLE_GLM5NEXT_HOST_SO") {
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
            let direct = p.join("out/libcrucible_glm5next_host.so");
            if direct.is_file() {
                found.push(direct);
            }
            if let Ok(sub) = fs::read_dir(&p) {
                for s in sub.flatten() {
                    let nested = s.path().join("out/libcrucible_glm5next_host.so");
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
        .unwrap_or_else(|| panic!("libcrucible_glm5next_host.so not found under {}", build_dir.display()))
}


// Lock the worker while driving its real admission and scheduling passes with a deterministic clock.
fn with_glm_batch(tag: &str, run: impl FnOnce(&mut Batch, &FakeClock)) {
    let ckpt = scratch(tag);
    write_glm53_ckpt(&ckpt, 0);
    let clock = Arc::new(FakeClock::at(100.0));
    let options = BatchOptions {
        checkpoint: ckpt.to_string_lossy().into_owned(),
        context: 65_536,
        streams: 4,
        prefill: Some(2048),
        prefill_interleave: 10,
        conversation_cache_mib: 2048,
        sink: Some(Arc::new(CaptureSink::default())),
        clock: Some(clock.clone()),
        ..BatchOptions::default()
    };
    let so = find_glm5next_host_so().with_file_name("libcrucible_glm5next_fixture.so");
    let backend = BatchedEngineBackend::start_with_link(options, move |argv, _, observer| {
        Ok(PluginServeLineLink::start(&so, Some("glm5next"), argv, observer)?)
    })
    .unwrap();
    {
        let mut batch = backend.state.lock().unwrap();
        run(&mut batch, &clock);
        for entry in batch.active.values() {
            entry.job.cancel_job();
        }
        batch.cancelled().unwrap();
        assert!(batch.active.is_empty());
    }
    backend.close().unwrap();
    fs::remove_dir_all(ckpt).unwrap();
}

fn enqueue(batch: &Batch, payload: crucible_chat::Dict) -> Arc<SchedJob> {
    let mut parts = JobParts::new(payload, 100.0);
    parts.capacity = 128;
    let job = SchedJob::from_parts(parts);
    batch.shared.add_pending(job.ids_len());
    assert!(batch.shared.jobs.put_nowait(job.clone()).is_ok());
    job
}

#[test]
fn glm_decoder_and_followup_cross_interleave_threshold() {
    for rows in [299, 300, 2048, 32_768] {
        with_glm_batch("threshold", |batch, clock| {
            enqueue(batch, dict! {"ids" => ints(&[4, 5]), "max_tokens" => 32_i64});
            assert!(batch.work_once().unwrap());
            assert!(batch.work_once().unwrap());
            assert_eq!(batch.active[&1].count, 2);
            clock.advance(0.05);
            enqueue(batch, dict! {"ids" => ints(&vec![7; rows]), "max_tokens" => 4_i64});
            eprintln!("GLM follow-up: {rows} uncached rows");
            assert!(batch.work_once().unwrap());
            assert_eq!(batch.active[&2].prefilled, rows.min(2048) as i64);
            assert_eq!(batch.active[&2].ready, rows <= 2048);
            if rows > 2048 {
                clock.advance(0.3);
                assert!(batch.work_once().unwrap());
                assert_eq!(batch.active[&1].count, 3);
                for chunk in 2..=16 {
                    assert!(batch.work_once().unwrap());
                    assert_eq!(batch.active[&2].prefilled, chunk * 2048);
                }
            }
            assert_eq!(batch.active[&2].count, 1);
            for _ in 0..32 {
                if batch.active.is_empty() {
                    break;
                }
                assert!(batch.work_once().unwrap());
            }
            assert!(batch.active.is_empty());
        });
    }
}

const GRID: usize = 2048;

fn branch(batch: &Batch, prefix: usize, suffix: usize, token: i64, tenant: char, cache: &str) -> Arc<SchedJob> {
    let mut ids = vec![23; prefix];
    ids.resize(prefix + suffix, token);
    enqueue(
        batch,
        dict! {
            "ids" => ints(&ids), "max_tokens" => 1_i64, "tenant" => tenant.to_string().repeat(64),
            "cache_control" => cache
        },
    )
}

fn computed(batch: &mut Batch, jobs: &[Arc<SchedJob>]) -> (i64, Vec<i64>) {
    for _ in 0..128 {
        if !batch.work_once().unwrap() {
            break;
        }
    }
    assert!(batch.active.is_empty() && batch.waiting.is_empty());
    let trace = batch.shared.trace.since(0.0);
    let rows: i64 = trace.iter().filter(|e| e.op == "prefill").map(|e| e.rows.unwrap()).sum();
    let hits: Vec<i64> = jobs
        .iter()
        .map(|job| {
            let events = job.events.drain();
            assert_eq!(events.len(), 2);
            assert_eq!(events[0].get("event").and_then(Value::as_str), Some("token"));
            let ids = job.payload["ids"].as_list().unwrap();
            assert_eq!(int_of(events[0].get("id")), int_of(ids.last()));
            assert_eq!(events[1].get("event").and_then(Value::as_str), Some("done"));
            let cached = int_of(events[1].get("cached_tokens")).unwrap();
            assert_eq!(int_of(events[1].get("prefill_tokens")), Some(job.ids_len() - cached));
            cached
        })
        .collect();
    let initial_opens = trace.iter().take_while(|e| e.op == "open").count();
    eprintln!("initial opens={initial_opens} computed={rows} restored={hits:?}");
    (rows, hits)
}

#[test]
fn glm_cold_branches_share_complete_grid_rows() {
    with_glm_batch("cold", |batch, _| {
        let jobs: Vec<_> = (1..=4).map(|t| branch(batch, 15 * GRID, GRID, t, 'a', "auto")).collect();
        let (rows, hits) = computed(batch, &jobs);
        assert_eq!(rows, 38_912);
        assert_eq!(hits, [0, 30_720, 30_720, 30_720]);
    });
}

#[test]
fn glm_cold_shared_history_extends_a_short_system_mark() {
    with_glm_batch("system-cut", |batch, _| {
        let jobs: Vec<_> = (1..=4)
            .map(|token| {
                let mut ids = vec![23; 3 * GRID];
                ids.resize(5 * GRID, token);
                enqueue(
                    batch,
                    dict! {
                        "ids" => ints(&ids), "max_tokens" => 1_i64, "shared_prefix_tokens" => 12_i64,
                        "cache_prefix_tokens" => 10_230_i64, "cache_control" => "auto"
                    },
                )
            })
            .collect();
        assert_eq!(computed(batch, &jobs), (11 * GRID as i64, vec![0, 6144, 6144, 6144]));
    });
}

#[test]
fn glm_build_job_transmits_the_upgraded_shared_prefix() {
    use crucible_server::request::Request;
    use crucible_server::sched::backend::{build_job, SubmitOptions};

    with_glm_batch("compact-cut", |batch, _| {
        let options = SubmitOptions {
            shared_prefix_tokens: Some(Value::Int(12)),
            cache_prefix_tokens: Some(Value::Int(10_230)),
            ..SubmitOptions::new()
        };
        let request = Request::new("completion", "crucible", 1, 0);
        let jobs: Vec<_> = (1..=4)
            .map(|token| {
                let mut ids = vec![23; 3 * GRID];
                ids.resize(5 * GRID, token);
                let job = build_job(&batch.shared, &ids, &request, &options).unwrap();
                batch.shared.add_pending(job.ids_len());
                assert!(batch.shared.jobs.put_nowait(job.clone()).is_ok());
                job
            })
            .collect();
        // Only the upgraded wire mark can save row 6144. The ordinary frontier is at row 8192.
        assert_eq!(computed(batch, &jobs), (22_528, vec![0, 6144, 6144, 6144]));
    });
}

#[test]
fn glm_cold_prefix_reassigns_after_cancellation() {
    with_glm_batch("cancel-prefix", |batch, _| {
        let jobs: Vec<_> = (1..=4).map(|t| branch(batch, 15 * GRID, GRID, t, 'a', "auto")).collect();
        for _ in 0..3 {
            assert!(batch.work_once().unwrap());
        }
        assert_eq!(batch.active.len(), 1);
        jobs[0].cancel_job();
        let (rows, hits) = computed(batch, &jobs[1..]);
        assert_eq!(rows, (3 + 15 + 3) * GRID as i64);
        assert_eq!(hits, [0, 30_720, 30_720]);
        assert_eq!(int_of(jobs[0].turn_get("cancel_prefill_tokens").as_ref()), Some(6144));
    });
}

#[test]
fn glm_cold_prefix_cancel_at_each_grid_boundary_releases_waiters() {
    // Exercise every cancellation boundary, including before admission and after capture.
    for stop in 0..=4 {
        with_glm_batch("cancel-grid", |batch, _| {
            let jobs: Vec<_> = (1..=4).map(|t| branch(batch, 4 * GRID, GRID, t, 'a', "auto")).collect();
            for _ in 0..stop {
                assert!(batch.work_once().unwrap());
            }
            jobs[0].cancel_job();
            jobs[1].cancel_job();
            let (rows, hits) = computed(batch, &jobs[2..]);
            let wasted = if stop == 4 { 0 } else { stop };
            assert_eq!(rows, (wasted + 6) * GRID as i64);
            assert_eq!(hits, [if stop == 4 { 8192 } else { 0 }, 8192]);
            assert_eq!(batch.free_contexts.len(), 4);
        });
    }
}

#[test]
fn glm_cold_prefix_does_not_hold_unrelated_or_bypass_requests() {
    with_glm_batch("isolation", |batch, _| {
        let jobs = [
            branch(batch, 3 * GRID, GRID, 1, 'a', "auto"),
            branch(batch, 3 * GRID, GRID, 2, 'b', "auto"),
            branch(batch, 3 * GRID, GRID, 3, 'a', "bypass"),
            branch(batch, 0, 4 * GRID, 4, 'a', "auto"),
        ];
        while batch.admit().unwrap() {}
        assert_eq!(batch.active.len(), 4);
        let (rows, hits) = computed(batch, &jobs);
        assert_eq!(rows, 16 * GRID as i64);
        assert_eq!(hits, [0; 4]);
    });
}

#[test]
fn glm_cold_unrelated_prompts_keep_four_opens_and_the_same_command_count() {
    with_glm_batch("unrelated", |batch, _| {
        let jobs: Vec<_> = (1..=4).map(|t| branch(batch, 0, 16 * GRID, t, 'a', "auto")).collect();
        while batch.admit().unwrap() {}
        assert_eq!(batch.active.len(), 4);
        assert_eq!(computed(batch, &jobs), (131_072, vec![0; 4]));
        assert_eq!(batch.shared.trace.since(0.0).len(), 4 + 4 * 16);
    });
}

#[test]
fn glm_cold_prefix_uses_only_complete_chunks_and_accepts_late_arrivals() {
    with_glm_batch("partial", |batch, _| {
        let a = branch(batch, 3 * GRID + 77, 2 * GRID, 1, 'a', "auto");
        let b = branch(batch, 3 * GRID + 77, 2 * GRID, 2, 'a', "auto");
        assert!(batch.work_once().unwrap());
        let c = branch(batch, 3 * GRID + 77, 2 * GRID, 3, 'a', "auto");
        let (rows, hits) = computed(batch, &[a, b, c]);
        assert_eq!(rows, (3 + 3 * 2) * GRID as i64 + 3 * 77);
        assert_eq!(hits, [0, 6144, 6144]);
    });
}

#[test]
fn live_dlopen_glm5next_host_plugin_speaks_batch_v1() {
    let so_path = find_glm5next_host_so();
    assert!(so_path.is_file(), "missing built host plugin at {}", so_path.display());

    let ckpt = scratch("live");
    write_glm53_ckpt(&ckpt, 0);
    let argv = vec![
        "crucible".to_string(),
        "serve".to_string(),
        ckpt.to_string_lossy().into_owned(),
        "--ctx".to_string(),
        "262144".to_string(),
        "--streams".to_string(),
        "2".to_string(),
        "--prefill".to_string(),
        "512".to_string(),
        "--vision".to_string(),
        "1".to_string(),
        "--session-replay".to_string(),
        "0".to_string(),
    ];
    let observer = Arc::new(Shared::new(
        EngineConfig::default(),
        Arc::new(SystemClock),
        Arc::new(CaptureSink::default()),
    ));
    let link = PluginServeLineLink::start(&so_path, Some("glm5next"), &argv, observer).unwrap();

    let ready = link.recv(5.0).expect("expected ready event");
    assert_eq!(ready.get("event").and_then(|v| v.as_str()), Some("ready"));
    assert_eq!(ready.get("family").and_then(|v| v.as_str()), Some("glm5next"));
    assert!(matches!(ready.get("has_vision"), Some(Value::Bool(true))));

    // Review M6 regression: verify the live "ready" event emitted by Glm5NextHostServe passes ReadyCheck::validate!
    let mut cfg = EngineConfig { context: 262_144, stop_ids: vec![154_820, 154_827, 154_829], ..EngineConfig::default() };
    let mut check = ReadyCheck {
        streams: 2,
        requested_prefill: Some(512),
        expected_contexts: vec![262_144, 262_144],
        free_contexts: vec![],
        requested_state_dir: None,
        state_disk: false,
        stage_job: false,
        prefill_rows: None,
        prefill_interleave: false,
        prefill_batch: false,
        prefill_batch_rows: None,
        requested_layout: (2, 262_144, 0),
        short_streams: 0,
        short_ctx: 0,
        memory_fit: None,
    };
    check.validate(&mut cfg, &ready).expect("ReadyCheck::validate must accept live glm5next ready event");
    assert_eq!(check.prefill_rows, Some(512));
    let expected = memory_fit::glm5next_stream_bytes(&Glm5NextConfig::flash_53(true), 262_144, true);
    assert_eq!(int_of(ready.get("slot_bytes")), Some(expected as i64));
    assert!(!check.prefill_interleave);
    assert!(cfg.ping_op);
    assert_eq!(cfg.engine_line_bytes, Some(16_777_216));

    link.send(r#"{"op":"ping"}"#).unwrap();
    let pong = link.recv(5.0).expect("expected ping batch_end");
    assert_eq!(pong.get("op").and_then(|v| v.as_str()), Some("ping"));

    // Phase 2A batch-v1 open + close round-trip through PluginServeLineLink.
    link.send(r#"{"op":"open","request_id":1,"request":{"ids":[10,20,30],"max_tokens":8}}"#).unwrap();
    let opened = link.recv(5.0).expect("expected opened event");
    assert_eq!(opened.get("event").and_then(|v| v.as_str()), Some("opened"));
    assert!(matches!(opened.get("request_id"), Some(Value::Int(1))));
    assert!(matches!(opened.get("slot_context"), Some(Value::Int(262_144))));
    let open_end = link.recv(5.0).expect("expected open batch_end");
    assert_eq!(open_end.get("op").and_then(|v| v.as_str()), Some("open"));

    link.send(r#"{"op":"close","request_id":1}"#).unwrap();
    let close_end = link.recv(5.0).expect("expected close batch_end");
    assert_eq!(close_end.get("op").and_then(|v| v.as_str()), Some("close"));

    link.send(r#"{"op":"shutdown"}"#).unwrap();
    let shut = link.recv(5.0).expect("expected shutdown batch_end");
    assert_eq!(shut.get("op").and_then(|v| v.as_str()), Some("shutdown"));

    let _ = fs::remove_dir_all(&ckpt);
}
