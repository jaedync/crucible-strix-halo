//! Phase 1 integration tests for DeepSeek-V4.1-Flash (`deepseek_v41` / `DeepseekV41ForCausalLM`):
//! fail-closed config validation, plugin discovery, 128 GiB UMA memory fit (with 188.833 GiB NVMe Engram
//! table excluded from VRAM), zero-config startup, and live `dlopen` of `libcrucible_deepseekv41_host.so`
//! through `PluginServeLineLink`.
#![allow(clippy::result_large_err)]
use crucible_chat::template::model_family;
use crucible_chat::Value;
use crucible_server::cli::formats::{
    self, DeepseekV41Config, DEEPSEEKV41_ENGINE_NAME, DEEPSEEKV41_MAX_POSITION_EMBEDDINGS,
};
use crucible_server::cli::hf_hub::HfOptions;
use crucible_server::cli::memory_fit::{self, DeepseekV41KvTier};
use crucible_server::cli::mtp_fetch::MtpFetchOptions;
use crucible_server::cli::plugin_link::{self, PluginServeLineLink};
use crucible_server::cli::uma_fit::{self, CheckpointFootprint, HostMemory, MemoryClass};
use crucible_server::cli::zero_config;
use crucible_server::sched::backend::{family_stop_ids, EngineConfig, Shared};
use crucible_server::sched::batch_backend::ReadyCheck;
use crucible_server::sched::clock::SystemClock;
use crucible_server::sched::lines::{int_of, CaptureSink};
use crucible_server::sched::link::EngineLink;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const KIB_PER_GIB: u64 = 1024 * 1024;
const MIB: u64 = 1 << 20;

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("crucible-deepseekv41-p1-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn deepseek_v41_flash_config_json() -> &'static str {
    r#"{
      "architectures": ["DeepseekV41ForCausalLM"],
      "model_type": "deepseek_v41",
      "text_config": {
        "model_type": "deepseek_v41_text",
        "vocab_size": 129280,
        "hidden_size": 5120,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "head_dim": 512,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "qk_rope_head_dim": 64,
        "sliding_window": 128,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "candidate_topk_blocks": 2048,
        "candidate_block_size": 8,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "n_shared_experts": 1,
        "moe_intermediate_size": 2304,
        "num_nextn_predict_layers": 3,
        "max_position_embeddings": 1048576,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "hidden_act": "silu",
        "eos_token_id": 1,
        "compress_ratios": [0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0],
        "kv_source_layer_ids": [2, 8, 14, 20],
        "engram_layer_ids": [1, 14]
      },
      "quantization_config": {
        "quant_method": "exl3",
        "codebook": "mul1",
        "head_bits": 6,
        "vision_bits": 6,
        "mtp_bits": 2
      }
    }"#
}

fn tiny_deepseek_v41_config_json() -> &'static str {
    r#"{
      "architectures": ["DeepseekV41ForCausalLM"],
      "model_type": "deepseek_v41",
      "text_config": {
        "model_type": "deepseek_v41_text",
        "vocab_size": 256,
        "hidden_size": 128,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "head_dim": 64,
        "q_lora_rank": 64,
        "o_lora_rank": 32,
        "o_groups": 2,
        "qk_rope_head_dim": 16,
        "sliding_window": 6,
        "index_n_heads": 2,
        "index_head_dim": 32,
        "index_topk": 4,
        "candidate_topk_blocks": 4,
        "candidate_block_size": 4,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 4,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": 64,
        "num_nextn_predict_layers": 0,
        "max_position_embeddings": 1024,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "hidden_act": "silu",
        "eos_token_id": 1,
        "compress_ratios": [0, 0, 2, 2, 1, 1],
        "kv_source_layer_ids": [2, 4],
        "index_source_layer_ids": [2, 4, 5],
        "candidate_source_layer_id": 4,
        "engram_layer_ids": [1],
        "engram_num_embeddings": [640],
        "engram_max_ngram_size": 3,
        "engram_vocab_size": 64,
        "engram_n_heads": 4,
        "engram_head_dim": 32,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": 256
      }
    }"#
}

fn write_flash_ckpt(dir: &Path, total_weight_bytes: u64) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), deepseek_v41_flash_config_json()).unwrap();
    if total_weight_bytes > 0 {
        fs::write(
            dir.join("model.safetensors.index.json"),
            format!(
                r#"{{"metadata":{{"total_size":{total_weight_bytes}}},"weight_map":{{"model.embed_tokens.weight":"model-00001-of-00018.safetensors"}}}}"#
            ),
        )
        .unwrap();
    }
    // Simulate SSD-streamed Engram sidecar file alongside checkpoint.
    fs::write(dir.join("ngram_embedding.safetensors"), vec![0u8; 4096]).unwrap();
}

#[test]
fn deepseekv41_config_validation_and_family_discovery() {
    let dir = scratch("cfg");
    fs::write(dir.join("config.json"), deepseek_v41_flash_config_json()).unwrap();

    assert!(formats::is_deepseekv41(&dir));
    assert!(!formats::is_glm5next(&dir));
    assert!(!formats::is_inkling2(&dir));
    assert_eq!(model_family(&dir), "deepseekv41");
    assert_eq!(plugin_link::checkpoint_family(&dir), "deepseekv41");
    assert_eq!(family_stop_ids(&dir), vec![1]);

    let cfg = formats::deepseekv41_config(&dir).unwrap();
    assert_eq!(cfg, DeepseekV41Config::flash_41(false));
    assert_eq!(cfg.max_position_embeddings, DEEPSEEKV41_MAX_POSITION_EMBEDDINGS);

    let fake_repo = dir.join("repo");
    let target = fake_repo.join("build/engine").join(DEEPSEEKV41_ENGINE_NAME);
    assert!(plugin_link::is_default_engine_target(&target.to_string_lossy(), &fake_repo));

    // Plugin lookup resolves libcrucible_deepseekv41.so from CRUCIBLE_PLUGIN_DIR.
    let pdir = dir.join("plugins");
    fs::create_dir_all(&pdir).unwrap();
    let so_path = pdir.join("libcrucible_deepseekv41.so");
    fs::write(&so_path, b"elf").unwrap();
    assert_eq!(plugin_link::find_plugin("deepseekv41", Some(&pdir.to_string_lossy()), None), Some(so_path));

    // Fail-closed checks: unsupported scoring_func, unsupported codebook, wrong compress_ratios length, wrong model_type.
    let bad_dir = scratch("bad");
    for (label, json) in [
        ("wrong_type", r#"{"model_type":"glm5_next"}"#),
        ("bad_scoring", r#"{"model_type":"deepseek_v41","text_config":{"scoring_func":"softmax"}}"#),
        (
            "bad_codebook",
            r#"{"model_type":"deepseek_v41","quantization_config":{"quant_method":"exl3","codebook":"mcg"}}"#,
        ),
        ("bad_ratios", r#"{"model_type":"deepseek_v41","text_config":{"num_hidden_layers":6,"compress_ratios":[0,0,2]}}"#),
    ] {
        fs::write(bad_dir.join("config.json"), json).unwrap();
        assert!(formats::deepseekv41_config(&bad_dir).is_err(), "expected failure for {label}");
    }

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&bad_dir);
}

#[test]
fn deepseekv41_128g_uma_fit_and_engram_ssd_exclusion() {
    let cfg = DeepseekV41Config::flash_41(false);

    // Exact byte checks matching engine/model/deepseekv41/arena_plan.h (KV + indexer + compressor state + engram history).
    // Without MTP: 16K = 16.57 MiB, 64K = 58.48 MiB, 256K = 226.10 MiB, 1M = 896.60 MiB.
    let s16k = memory_fit::deepseekv41_stream_bytes(&cfg, 16_384, false);
    let s64k = memory_fit::deepseekv41_stream_bytes(&cfg, 65_536, false);
    let s256k = memory_fit::deepseekv41_stream_bytes(&cfg, 262_144, false);
    let s1m = memory_fit::deepseekv41_stream_bytes(&cfg, 1_048_576, false);
    assert!((s16k as f64 / MIB as f64 - 16.57).abs() < 0.05, "16K={s16k}");
    assert!((s64k as f64 / MIB as f64 - 58.48).abs() < 0.05, "64K={s64k}");
    assert!((s256k as f64 / MIB as f64 - 226.10).abs() < 0.05, "256K={s256k}");
    assert!((s1m as f64 / MIB as f64 - 896.60).abs() < 0.05, "1M={s1m}");

    // FP8 and BF16 precision tiers grow monotonically above native FP4/FP8.
    let s256k_fp8 = memory_fit::deepseekv41_stream_bytes_with_tier(&cfg, 262_144, false, DeepseekV41KvTier::Fp8);
    let s256k_bf16 = memory_fit::deepseekv41_stream_bytes_with_tier(&cfg, 262_144, false, DeepseekV41KvTier::Bf16);
    assert!(s256k < s256k_fp8 && s256k_fp8 < s256k_bf16);

    // Real turboderp 1.68bpw Text + DSpark weight footprint: 122,782,549,664 B (~114.350 GiB).
    let weights_text_dspark: u64 = 122_782_549_664;
    let engram_ssd_bytes: u64 = 202_758_032_904; // 188.833 GiB (NVMe-only, never VRAM!)
    let host_128 = HostMemory {
        mem_total_kb: Some(131_156_768),      // 125.08 GiB MemTotal on Strix Halo 128 GB
        mem_available_kb: Some(123 * KIB_PER_GIB),
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let budget_128 = uma_fit::glm5next_budget_bytes(&host_128).unwrap();
    let reserve_6g = (uma_fit::DEEPSEEKV41_RESERVE_MIB_128G as u64) * MIB;

    // Both 4 x 256K and 1 x 1M fit cleanly inside 128 GiB UMA!
    assert!(memory_fit::deepseekv41_fits_uma(budget_128, weights_text_dspark, reserve_6g, &cfg, 4, 262_144, 0, true).is_ok());
    assert!(memory_fit::deepseekv41_fits_uma(budget_128, weights_text_dspark, reserve_6g, &cfg, 1, 1_048_576, 0, true).is_ok());
    // Oversized 8 x 1M exceeds 128 GiB UMA and must be refused.
    assert!(memory_fit::deepseekv41_fits_uma(budget_128, weights_text_dspark, reserve_6g, &cfg, 8, 1_048_576, 0, true).is_err());

    // Recommendation on 128 GiB UMA picks 4 x 256K even with 188.833 GiB Engram sidecar present!
    let fp = CheckpointFootprint {
        weights_bytes: weights_text_dspark,
        ple_bytes: engram_ssd_bytes,
        is_qwen4: false,
        is_qwen4_dense: false,
        is_hy4: false,
        is_inkling2: false,
        inkling2_config: None,
        is_glm5next: false,
        glm5next_config: None,
        is_deepseekv41: true,
        deepseekv41_config: Some(cfg),
        slot_256k_bytes: memory_fit::deepseekv41_stream_bytes(&DeepseekV41Config::flash_41(false), 262_144, true),
        mtp_window: 0,
    };
    let rec = uma_fit::recommend_defaults(&host_128, &fp, false).unwrap();
    assert_eq!((rec.streams, rec.ctx, rec.conversation_cache_mib), (4, 262_144, 0));

    // Zero-config pre-flight injects 4 x 256K and accepts explicit 1 x 1M; refuses 8 x 1M.
    let ckpt = scratch("zcfg");
    write_flash_ckpt(&ckpt, weights_text_dspark);
    let ckpt_s = ckpt.to_string_lossy().into_owned();
    let hf = HfOptions { offline: true, ..HfOptions::default() };
    let mtp = MtpFetchOptions { offline: true, ..MtpFetchOptions::default() };

    let argv_default: Vec<String> = vec!["crucible-server".into(), ckpt_s.clone()];
    let prep = zero_config::prepare_serve_with(&argv_default, Some("1"), &host_128, &hf, &mtp).unwrap();
    assert!(!prep.set_ple_host);
    assert!(prep.argv.windows(2).any(|p| p == ["--streams", "4"]));
    assert!(prep.argv.windows(2).any(|p| p == ["--ctx", "262144"]));

    let argv_1m: Vec<String> =
        ["crucible-server", &ckpt_s, "--streams", "1", "--ctx", "1048576"].iter().map(|s| s.to_string()).collect();
    assert!(zero_config::prepare_serve_with(&argv_1m, None, &host_128, &hf, &mtp).is_ok());

    let argv_oom: Vec<String> =
        ["crucible-server", &ckpt_s, "--streams", "8", "--ctx", "1048576"].iter().map(|s| s.to_string()).collect();
    assert!(zero_config::prepare_serve_with(&argv_oom, None, &host_128, &hf, &mtp).is_err());

    let _ = fs::remove_dir_all(&ckpt);
}

fn find_deepseekv41_host_so() -> PathBuf {
    if let Ok(explicit) = std::env::var("CRUCIBLE_DEEPSEEKV41_HOST_SO") {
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
            let direct = p.join("out/libcrucible_deepseekv41_host.so");
            if direct.is_file() {
                found.push(direct);
            }
            if let Ok(sub) = fs::read_dir(&p) {
                for s in sub.flatten() {
                    let nested = s.path().join("out/libcrucible_deepseekv41_host.so");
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
        .unwrap_or_else(|| panic!("libcrucible_deepseekv41_host.so not found under {}", build_dir.display()))
}

#[test]
fn deepseekv41_live_dlopen_plugin_serve_line_link() {
    let so = find_deepseekv41_host_so();
    let ckpt = scratch("live");
    fs::write(ckpt.join("config.json"), tiny_deepseek_v41_config_json()).unwrap();
    let ckpt_s = ckpt.to_string_lossy().into_owned();

    let shared = Arc::new(Shared::new(
        EngineConfig::default(),
        Arc::new(SystemClock),
        Arc::new(CaptureSink::default()),
    ));
    let argv: Vec<String> = vec![
        "crucible-deepseekv41".into(),
        "serve".into(),
        ckpt_s,
        "--ctx".into(),
        "128".into(),
        "--streams".into(),
        "2".into(),
        "--prefill".into(),
        "64".into(),
    ];
    let link = PluginServeLineLink::start(&so, Some("deepseekv41"), &argv, shared).unwrap();

    // Ready line reports family="deepseekv41", model.arch="deepseek_v41", and passes ReadyCheck::validate!
    let ready = link.recv(5.0).expect("ready event");
    assert_eq!(ready.get("event").and_then(Value::as_str), Some("ready"));
    assert_eq!(ready.get("family").and_then(Value::as_str), Some("deepseekv41"));
    assert_eq!(ready.get("model").and_then(|m| m.get("arch")).and_then(Value::as_str), Some("deepseek_v41"));

    let mut ecfg = EngineConfig { context: 128, stop_ids: vec![1], ..EngineConfig::default() };
    let mut check = ReadyCheck {
        streams: 2,
        requested_prefill: Some(64),
        expected_contexts: vec![128, 128],
        free_contexts: vec![],
        requested_state_dir: None,
        state_disk: false,
        stage_job: false,
        prefill_rows: None,
        prefill_interleave: false,
        prefill_batch: false,
        prefill_batch_rows: None,
        requested_layout: (2, 128, 0),
        short_streams: 0,
        short_ctx: 0,
        memory_fit: None,
    };
    check.validate(&mut ecfg, &ready).expect("ReadyCheck::validate must accept live deepseekv41 ready event");
    assert_eq!(check.prefill_rows, Some(64));
    assert!(ecfg.ping_op);
    assert_eq!(int_of(ready.get("layers")), Some(6));

    // Ping -> batch_end(ping)
    link.send(r#"{"op":"ping"}"#).unwrap();
    let pong = link.recv(5.0).expect("ping end");
    assert_eq!(pong.get("event").and_then(Value::as_str), Some("batch_end"));
    assert_eq!(pong.get("op").and_then(Value::as_str), Some("ping"));

    // Open -> prefill -> step -> done -> shutdown
    link.send(r#"{"op":"open","request_id":1,"request":{"ids":[3,4,5],"max_tokens":2,"temperature":0.0}}"#).unwrap();
    let opened = link.recv(5.0).expect("opened");
    assert_eq!(opened.get("event").and_then(Value::as_str), Some("opened"));
    let _open_end = link.recv(5.0).expect("open end");

    link.send(r#"{"op":"prefill","request_id":1}"#).unwrap();
    let tok1 = link.recv(5.0).expect("tok1");
    assert_eq!(tok1.get("event").and_then(Value::as_str), Some("token"));
    let _pre_end = link.recv(5.0).expect("prefill end");

    link.send(r#"{"op":"step","request_ids":[1]}"#).unwrap();
    let tok2 = link.recv(5.0).expect("tok2");
    assert_eq!(tok2.get("event").and_then(Value::as_str), Some("token"));
    let done = link.recv(5.0).expect("done");
    assert_eq!(done.get("event").and_then(Value::as_str), Some("done"));
    let _step_end = link.recv(5.0).expect("step end");

    link.send(r#"{"op":"shutdown"}"#).unwrap();
    let shut = link.recv(5.0).expect("shutdown end");
    assert_eq!(shut.get("event").and_then(Value::as_str), Some("batch_end"));
    assert_eq!(shut.get("op").and_then(Value::as_str), Some("shutdown"));

    let sink = CaptureSink::default();
    link.shutdown(5.0, &sink).unwrap();
    assert_eq!(link.wait(5.0), Some(0));
    let _ = fs::remove_dir_all(&ckpt);
}
