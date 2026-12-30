//! Allocation oracles for the shared CLI and direct startup estimates.
use super::*;
use crate::testkit::TestDir;

#[test]
fn bf16_paged_layout_shares_one_rounded_context_across_full_and_short_lanes() {
    let ink = formats::Inkling2Config::mini(true);
    let muse = formats::MuseGlimmerConfig::model_15_30b();
    for ctx in [4096_i64, 16_384, 16_385, 32_769, 262_144, 1_048_576] {
        let table = |n: u64| (n.div_ceil(64) + 1) * 8;
        let ink_lane = |n: u64| {
            let swa = 40 * n.min(1024) * 4096;
            let conv = 48 * 6656 * 3 * 4;
            let draft = (2 * n.min(1024) + n) * 8192 + 9216;
            swa + conv + draft + 64 * 32_768 + table(n)
        };
        let muse_lane = |n: u64| 39 * n.min(2048) * 1024 + 64 * 13_312 + table(n);
        let n = ctx as u64;
        let ink_pool = n.div_ceil(8192).max(2) * 8192 * 32_768;
        let muse_pool = n.div_ceil(16384).max(2) * 16384 * 13_312;
        let workspace = memory_fit::muse_glimmer_workspace_bytes(&muse, 8, 2048, false);
        let ink_need = ink_pool + 5 * ink_lane(n) + 3 * ink_lane(513);
        let muse_need = muse_pool + 5 * muse_lane(n) + 3 * muse_lane(513) + workspace;
        for extra in [0, 1] {
            let expected = |need| if extra == 0 { Ok(need) } else { Err(need) };
            assert_eq!(memory_fit::inkling2_layout_fits_uma(
                ink_need - extra, 0, 0, &ink, 5, ctx, 3, 513, 0, true,
            ), expected(ink_need));
            assert_eq!(memory_fit::muse_glimmer_layout_fits_uma(
                muse_need - extra, 0, 0, &muse, 5, ctx, 3, 513, 0, false,
            ), expected(muse_need));
        }
    }
}

#[test]
fn bf16_paged_floor_is_charged_once_in_preflight_and_direct_startup() {
    use crate::cli::zero_config::prepare_serve_with;
    let moe = MoeFit::resolve(None, Some(128), false);
    let ctx = 8192;
    for (family, segment_mib) in [(FamilyId::Inkling, 256_u64), (FamilyId::MuseGlimmer, 208)] {
        let dir = TestDir::checkpoint("bf16-floor", family);
        dir.write("model.safetensors.index.json", r#"{"metadata":{"total_size":15032385536}}"#);
        let weights = 14 * BYTES_PER_GIB;
        let reserve = BYTES_PER_GIB;
        let exact = std::env::var("CRUCIBLE_EXACT").as_deref() == Ok("1");
        let base = if family == FamilyId::Inkling {
            let cfg = formats::inkling2_config(&dir.0).unwrap();
            assert!(!cfg.has_mtp);
            memory_fit::inkling2_fits_uma(u64::MAX, weights, reserve, &cfg, 4, ctx, 0, false).unwrap()
                + moe.inkling_workspace(4, exact)
        } else {
            let cfg = formats::muse_glimmer_config(&dir.0).unwrap();
            memory_fit::muse_glimmer_layout_fits_uma_with_prefill(
                u64::MAX, weights, reserve, &cfg, 4, ctx, 0, 0, 0, 128, false,
            ).unwrap()
        };
        for floor in [1, 2, 3, 256] {
            let need = base + (floor * segment_mib * BYTES_PER_MIB) - 2 * segment_mib * BYTES_PER_MIB;
            for deficit in [0, 1] {
                let host = HostMemory {
                    mem_total_kb: Some(128 << 20), mem_available_kb: None,
                    hard_cap_kb: Some(need.div_ceil(1024) - deficit), kfd_gfx: vec![], class: MemoryClass::Full128G,
                };
                let argv = ["crucible", "--offline", "--no-state-dir", dir.0.to_str().unwrap(), "--streams=4",
                    "--ctx=8192", "--prefill=128", "--memory-reserve-gib=1", "--conversation-cache-mib=0",
                    &format!("--kv-min-segments={floor}")].map(String::from);
                let result = prepare_serve_with(&argv, None, &host, &Default::default(), &Default::default());
                assert_eq!(result.is_ok(), deficit == 0, "{family:?} floor {floor}: {result:?}");
                let direct = check_serve_text_uma(&ServeVisionCheck {
                    checkpoint: &dir.0, host: &host, streams: 4, ctx, short_streams: 0, short_ctx: 0,
                    cache_mib: 0, reserve_override_mib: Some(1024), static_backend: false, kv_min_segments: floor,
                    moe_base: moe, ple_host_active: false, mtp_window: 0, kv_cache_dtype: None,
                    expert_stream: None, draft_overlay: None,
                });
                assert_eq!(matches!(direct, VisionUmaOutcome::Fit), deficit == 0, "{family:?} floor {floor}");
            }
        }
    }
}

#[test]
fn bf16_inventory_reports_private_lane_bytes_and_serial_keeps_contiguous_rows() {
    let table = 4097 * 8;
    for (family, private) in [
        (FamilyId::Inkling, 162 * BYTES_PER_MIB + 3_833_856 + table),
        (FamilyId::MuseGlimmer, 78 * BYTES_PER_MIB + 64 * 13_312 + table),
    ] {
        let dir = TestDir::checkpoint("bf16-inventory", family);
        assert_eq!(measure_checkpoint(&dir.0).slot_256k_bytes, private, "{family:?}");
    }
    let ink = formats::Inkling2Config::mini(true);
    let muse = formats::MuseGlimmerConfig::model_15_30b();
    for ctx in [128, 8193, 262_144] {
        let layout = memory_fit::Bf16Layout { full: (1, ctx), serial: true, ..Default::default() };
        assert_eq!(layout.inkling(&ink, true), memory_fit::inkling2_stream_bytes(&ink, ctx, true));
        assert_eq!(layout.muse(&muse), memory_fit::muse_glimmer_stream_bytes(&muse, ctx));
    }
}

#[test]
fn bf16_paged_admission_refuses_invalid_geometry_and_overflow() {
    let mut ink = formats::Inkling2Config::mini(true);
    let mut muse = formats::MuseGlimmerConfig::model_15_30b();
    for (width, ctx, min_segments) in [(9, 4096, 2), (1, 1_048_577, 2), (1, 4096, 257)] {
        let layout = memory_fit::Bf16Layout { full: (width, ctx), min_segments, ..Default::default() };
        assert_eq!(layout.inkling(&ink, true), u64::MAX);
        assert_eq!(layout.muse(&muse), u64::MAX);
    }
    ink.head_dim = i64::MAX;
    muse.head_dim = i64::MAX;
    assert_eq!(memory_fit::inkling2_fits_uma(u64::MAX, 0, 0, &ink, 8, 4096, 0, true), Err(u64::MAX));
    assert_eq!(memory_fit::muse_glimmer_layout_fits_uma(
        u64::MAX, 0, 0, &muse, 8, 4096, 0, 0, 0, false,
    ), Err(u64::MAX));
}

fn qsa(model: &str, layout: QsaLayout, moe: MoeFit) -> UmaBudget {
    let dir = TestDir::new(std::thread::current().name().unwrap_or("qsa-admission"));
    dir.write("config.json", &format!(r#"{{"model_type":"{model}","hidden_size":2048}}"#));
    let (fp, storage, moe) = measure_checkpoint_for_window(&dir.0, 4096, None, moe);
    assert_eq!(fp.family.is_qwen4(), model == "qwen4_moe");
    layout.budget(&dir.0, &fp, storage, moe)
}

#[test]
fn qsa_zero_cache_has_a_floor_only_for_the_shared_pool() {
    for (static_backend, short_streams, cache_mib, expected) in
        [(false, 0, 0, 2048), (true, 0, 0, 0), (false, 1, 0, 0), (false, 0, 1024, 1024)]
    {
        let layout = QsaLayout {
            streams: 2,
            ctx: 8192,
            short_ctx: 2048,
            static_backend,
            short_streams,
            cache_mib,
            ..Default::default()
        };
        assert_eq!(qsa("qwen4_moe", layout, MoeFit::default()).cache, expected * BYTES_PER_MIB);
    }
}

#[test]
fn paged_join_prices_one_cut_buffer_independent_of_step_width() {
    let dir = TestDir::checkpoint("paged-cut", FamilyId::Qwen4Moe);
    let (fp, storage, moe) = measure_checkpoint_for_window(&dir.0, 4096, None, MoeFit::default());
    let cost = |width, prefill| {
        let run = MoeFit { prefill: Some(prefill), ..moe };
        let layout = QsaLayout { streams: width, ctx: CTX_DEFAULT, ..Default::default() };
        layout.budget(&dir.0, &fp, storage, run).state_and_scratch - run.stage_bytes(true)
    };
    let joined = std::env::var("CRUCIBLE_PF_LAUNCH_ROWS").map_or(true, |s| s.contains('+'));
    let enabled = joined && std::env::var("CRUCIBLE_PAGED_CUT").as_deref() != Ok("0")
        && std::env::var("CRUCIBLE_EXACT").as_deref() != Ok("1");
    for width in [1, 8, 16] {
        let extra = if enabled { storage.recurrent_bytes(true) } else { 0 };
        assert_eq!(cost(width, 4096), cost(width, 0) + extra);
    }
}

#[test]
fn glm_zero_cache_covers_the_store_and_the_incoming_checkpoint() {
    let mut cfg = formats::Glm5NextConfig::flash_53(false);
    for (heads, expected) in [(64, 512 * BYTES_PER_MIB), (128, 4 * (34 * 16384 * (256 + 36) + 11 * 4096 + 16384))] {
        cfg.kda_num_heads = heads;
        let fit =
            |cache| memory_fit::glm5next_layout_fits_uma(u64::MAX, 0, 0, &cfg, 1, 4096, 0, 0, cache, true).unwrap();
        assert_eq!(fit(0), fit(1024) - 1024 * BYTES_PER_MIB + expected);
        let checkpoint = 34 * heads as u64 * 128 * (256 + 36) + 11 * 4096 + 16384;
        assert_eq!(fit(1), fit(1024) - 1024 * BYTES_PER_MIB + 4 * checkpoint);
    }
}

#[test]
fn deepseek_zero_uses_the_store_floor_not_the_glm_default() {
    let cfg = formats::DeepseekV41Config::flash_41(false);
    for (mtp, checkpoint) in [(true, 2_930_704), (false, 2_727_952)] {
        let fit = |cache| {
            memory_fit::deepseekv41_layout_fits_uma_with_vision(
                u64::MAX,
                0,
                0,
                &cfg,
                1,
                4096,
                0,
                0,
                cache,
                256,
                mtp,
                false,
            )
            .unwrap()
        };
        assert_eq!(fit(0), fit(512) - 512 * BYTES_PER_MIB + 4 * checkpoint);
        assert_eq!(fit(1), fit(0));
    }
}

#[test]
fn qsa_vision_prices_the_encoder_and_each_live_image_slot() {
    for (model, hidden) in [("qwen4_moe", 2048), ("qwen4_exp", 2560)] {
        let moe = MoeFit { prefill: Some(256), ..Default::default() };
        let text = QsaLayout { streams: 8, ctx: 262_144, ..Default::default() };
        let vision = QsaLayout { vision: true, ..text };
        let delta = qsa(model, vision, moe).total() - qsa(model, text, moe).total();
        let slot = 72 * BYTES_PER_MIB + (256 + 8190) * hidden * 2 + 262_144 * 16;
        assert_eq!(delta, 456 * BYTES_PER_MIB + 8 * slot, "{model}");
        let serial = MoeFit { serial: true, ..moe };
        let text = QsaLayout { streams: 1, static_backend: true, ..text };
        let vision = QsaLayout { vision: true, ..text };
        let delta = qsa(model, vision, serial).total() - qsa(model, text, serial).total();
        assert_eq!(delta, 528 * BYTES_PER_MIB + 262_144 * (2 * hidden + 16), "{model} serial");
    }
}

#[test]
fn qwen4_dflash_charges_shared_q4_q8_arenas_bulk_taps_and_slot_rings() {
    for streams in [1, 8, 16] {
        let layout = QsaLayout { streams, ctx: 262_144, ..Default::default() };
        let target = MoeFit { prefill: Some(256), ..Default::default() };
        let draft = MoeFit { dflash: true, ..target };
        let delta = qsa("qwen4_moe", layout, draft).total() - qsa("qwen4_moe", layout, target).total();
        let arena = 410_192_384 + 8_304_128 + streams as u64 * 10_485_760;
        assert_eq!(delta, (arena + 256 * 40_960).max(410_192_384 + 41_943_040));
        let zero = MoeFit { prefill: Some(0), ..draft };
        let plain = MoeFit { dflash: false, ..zero };
        let zero_delta = qsa("qwen4_moe", layout, zero).total() - qsa("qwen4_moe", layout, plain).total();
        assert_eq!(delta, zero_delta);
        let joined = MoeFit { prefill: Some(4096), ..draft };
        let plain = MoeFit { dflash: false, ..joined };
        let delta = qsa("qwen4_moe", layout, joined).total() - qsa("qwen4_moe", layout, plain).total();
        assert_eq!(delta, arena + 19_968 * 40_960);
    }
}

#[test]
fn inkling_mtp_defaults_to_full_attention_when_local_layers_are_absent() {
    let dir = TestDir::new("inkling-mtp-layers");
    dir.write("config.json", r#"{"model_type":"inkling2_loop","mtp_config":{"num_hidden_layers":3}}"#);
    let cfg = formats::inkling2_config(&dir.0).unwrap();
    assert_eq!((cfg.mtp_full_layers, cfg.mtp_sliding_layers), (3, 0));
}

#[test]
fn inkling_rejects_unsupported_loop_counts_before_counting_visits() {
    let dir = TestDir::new("inkling-mtp-loop");
    dir.write("config.json", r#"{"model_type":"inkling2_loop","loop_config":{"num_passes":9223372036854775807}}"#);
    assert!(formats::inkling2_config(&dir.0).is_err());
}

#[test]
fn inkling_draft_upload_includes_the_host_copy_before_session_allocation() {
    let dir = TestDir::new("inkling-draft-peak");
    dir.write("config.json", r#"{"model_type":"inkling2_loop"}"#);
    let fp = measure_checkpoint(&dir.0);
    let layout = UmaDefaults {
        class: MemoryClass::Full128G,
        streams: 1,
        ctx: 1024,
        short_ctx: 0,
        short_streams: 0,
        host_reserve_mib: 0,
        conversation_cache_mib: 0,
    };
    for (dflash, peak) in [(true, 2 * 989_966_848), (false, 1_271_591_488 + 747_827_968 - 635_795_744)] {
        let cfg = formats::Inkling2Config::mini(!dflash);
        let moe = MoeFit { prefill: Some(256), dflash, ..Default::default() };
        let need = layout.inkling_fit(u64::MAX, &fp, &cfg, moe, false).unwrap();
        assert!(need >= peak, "dflash={dflash} {need} < {peak}");
        assert_eq!(layout.inkling_fit(need - 1, &fp, &cfg, moe, false), Err(need));
    }
}

#[test]
fn inkling_mtp_allocates_one_warm_workspace_and_one_verification_buffer() {
    let dir = TestDir::new("inkling-mtp-fit");
    dir.write("config.json", r#"{"model_type":"inkling2_loop"}"#);
    let fp = measure_checkpoint(&dir.0);
    let cfg = formats::Inkling2Config::mini(true);
    // Three rows of convolution history and one FP32 recurrent vector.
    let target = (40 * 1024 + 8 * 4096) * 4096 + 48 * 6656 * 3 * 4;
    assert_eq!(memory_fit::inkling2_stream_bytes(&cfg, 4096, true), target + (2 * 1024 + 4096) * 8192 + 9216);
    for (rows, extra) in [(256, 40_694_528), (2048, 137_949_952), (4096, 249_099_008)] {
        for streams in [1, 8] {
            let layout = UmaDefaults {
                class: MemoryClass::Full128G,
                streams,
                ctx: 65_536,
                short_ctx: 0,
                short_streams: 0,
                host_reserve_mib: 0,
                conversation_cache_mib: 0,
            };
            let moe = MoeFit { prefill: Some(rows), ..Default::default() };
            let need = layout.inkling_fit(u64::MAX, &fp, &cfg, moe, false).unwrap();
            let base = fp.weights_bytes
                + fp.head_screen_bytes
                + moe.inkling_workspace(streams, false)
                + memory_fit::inkling2_fits_uma(u64::MAX, 0, 0, &cfg, streams, 65_536, 0, true).unwrap();
            assert_eq!(need - base, extra + 112_032_224);
        }
    }
}

#[test]
fn muse_vision_auto_fit_counts_a_session_workspace_and_live_host_pixels() {
    let ckpt = TestDir::new("muse-vision-auto");
    ckpt.write("config.json", r#"{"model_type":"muse_glimmer","text_config":{},
        "vision_config":{"model_type":"muse_glimmer_vision","patch_size":14,"merge_size":2}}"#);
    ckpt.write("model.safetensors.index.json", r#"{"metadata":{"total_size":19327352832}}"#);
    let args = ["crucible", "--offline", "--no-state-dir", ckpt.0.to_str().unwrap(), "--streams=2", "--ctx=4096",
        "--conversation-cache-mib=0", "--memory-reserve-gib=8", "--prefill=128"].map(String::from);
    let prepare = |vision, bytes: u64| {
        let host = HostMemory {
            mem_total_kb: Some(128 << 20), mem_available_kb: None, hard_cap_kb: Some(bytes.div_ceil(1024)),
            kfd_gfx: vec![], class: MemoryClass::Full128G,
        };
        let mut cmd = args.to_vec();
        cmd.push(if vision { "--vision" } else { "--no-vision" }.into());
        crate::cli::zero_config::prepare_serve_with(&cmd, None, &host, &Default::default(), &Default::default())
    };
    let cfg = formats::MuseGlimmerConfig::model_15_30b();
    let text = memory_fit::muse_glimmer_layout_fits_uma_with_prefill(
        u64::MAX, 18 << 30, 8 << 30, &cfg, 2, 4096, 0, 0, 0, 128, false,
    ).unwrap();
    let host = 2 * (3 * 4096 * 28 * 28 * 3 + (104 << 20));
    let active = text + 1_459_475_456 + 807_272_448 + host;
    for (vision, bytes) in [(false, text), (true, active)] {
        prepare(vision, bytes).unwrap();
        let err = prepare(vision, bytes - 1024).unwrap_err();
        assert!(err.contains("UMA"), "{err}");
    }
}

#[test]
fn muse_vision_replaces_packed_image_bytes_instead_of_charging_the_tower_twice() {
    let dir = TestDir::new("muse-vision-weights");
    dir.write("config.json", r#"{"model_type":"muse_glimmer","text_config":{},"vision_config":{}}"#);
    dir.write("model.safetensors.index.json", r#"{"weight_map":{
        "model.vision_tower.patch_embedder.patch_embedding.weight":"model.safetensors",
        "model.vision_adapter.fc1.trellis":"model.safetensors",
        "model.vision_projection.mul1":"model.safetensors",
        "lm_head.trellis":"model.safetensors"}}"#);
    let header = r#"{"model.vision_tower.patch_embedder.patch_embedding.weight":{"dtype":"F16","data_offsets":[0,256]},
        "model.vision_adapter.fc1.trellis":{"dtype":"I16","data_offsets":[256,768]},
        "model.vision_projection.mul1":{"dtype":"I32","data_offsets":[768,772]},
        "lm_head.trellis":{"dtype":"I16","data_offsets":[772,1796]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.resize(file.len() + 1796, 0);
    fs::write(dir.0.join("model.safetensors"), &file).unwrap();
    let bytes = |vision| {
        measure_checkpoint_for_run(&dir.0, 0, None, MoeFit::default(), vision, None).unwrap().0.weights_bytes
    };
    assert_eq!(bytes(false), file.len() as u64);
    assert_eq!(bytes(true), file.len() as u64 - 772 + 1_459_475_456);
}

#[test]
fn muse_exact_defaults_to_256_rows_without_an_expansion_tile() {
    let cfg = formats::MuseGlimmerConfig::model_15_30b();
    let layout = crate::cli::muse_fit::Layout {
        kv: memory_fit::Bf16Layout { full: (1, 4096), ..Default::default() },
        cache_mib: 0,
        prefill_rows: 0,
        draft: None,
        exact: true,
        vision: false,
    };
    let fast =
        memory_fit::muse_glimmer_layout_fits_uma_with_prefill(u64::MAX, 0, 0, &cfg, 1, 4096, 0, 0, 0, 256, false)
            .unwrap();
    let exact = fast - 2 * 6656 * 19968;
    assert_eq!(layout.fits(exact, 0, 0, &cfg), Ok(exact));
    assert_eq!(layout.fits(exact - 1, 0, 0, &cfg), Err(exact));
}

#[test]
fn muse_glimmer_adds_the_draft_ring_and_pending_taps_per_slot() {
    let cfg = formats::MuseGlimmerConfig::model_15_30b();
    let fit =
        |streams| memory_fit::muse_glimmer_layout_fits_uma(u64::MAX, 0, 0, &cfg, streams, 4096, 0, 0, 0, true).unwrap();
    let ring = 5 * 2048 * 1024 * 4;
    let taps = 128 * 5 * 6656 * 4;
    let shared = |n| memory_fit::muse_glimmer_workspace_bytes(&cfg, n, 2048, true);
    assert_eq!(
        (fit(8) - shared(8)) - (fit(7) - shared(7)),
        39 * 2048 * 1024 + 64 * 13_312 + 65 * 8 + ring + taps
    );
}

// Match the 45 dense tensors and 36 linear maps of kMuseGlimmer15DFlash. A sparse
// file exercises the actual header reader without materializing a multi-GiB assistant.
fn muse_pack(path: &Path, dense: &str, bits: u64) -> fs::File {
    use std::io::Write;
    let d = 6656u64;
    let mut vectors = vec![256 * d, 202048 * 256, 202048 * 256, d, d];
    let mut maps = vec![(5 * d, d)];
    for _ in 0..5 {
        vectors.extend([4 * d, 4 * d, d * 1664, d * 1664, d, d, 128, 128]);
        maps.extend([(d, 4096), (d, 1024), (d, 1024), (4096, d), (d, 19968), (d, 19968), (19968, d)]);
    }
    let mut tensors = Vec::new();
    let mut end = 0u64;
    let mut add = |suffix: &str, dtype: &str, bytes: u64| {
        let id = tensors.len();
        let start = end;
        end += bytes;
        tensors.push(format!(r#""{id}.{suffix}":{{"dtype":"{dtype}","data_offsets":[{start},{end}]}}"#));
    };
    let elem = if dense == "F32" { 4 } else { 2 };
    for n in vectors {
        add("weight", dense, n * elem);
    }
    for (input, output) in maps {
        if bits == 16 {
            add("weight", dense, input * output * elem);
        } else {
            add("trellis", "I16", input * output * bits / 8);
            add("suh", "F16", input * 2);
            add("svh", "F16", output * 2);
            add("mul1", "I32", 4);
        }
    }
    let header = format!("{{{}}}", tensors.join(","));
    let mut f = fs::File::create(path).unwrap();
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.set_len(8 + header.len() as u64 + end).unwrap();
    f
}

#[test]
fn muse_glimmer_auto_fit_measures_dense_and_packed_assistants() {
    let ckpt = TestDir::new("muse-target");
    let draft = TestDir::new("muse-assistant");
    ckpt.write("config.json", r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#);
    ckpt.write("model.safetensors.index.json", r#"{"metadata":{"total_size":19327352832}}"#);
    draft.write(
        "config.json",
        r#"{"architectures":["DFlash2DraftModel"],"hidden_size":6656,
        "num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
        "sliding_window":2048,"intermediate_size":19968,"dflash_config":{"target_layer_ids":[1,13,25,37,49],
        "block_size":16,"selector_rank":256,"selector_top_k":16,"conv_kernel_size":2,"conv_group_size":16}}"#,
    );
    let args = [
        "crucible",
        "--offline",
        "--no-state-dir",
        ckpt.0.to_str().unwrap(),
        "--dflash",
        draft.0.to_str().unwrap(),
        "--dflash-tree",
        "--streams=8",
        "--ctx=32768",
        "--conversation-cache-mib=0",
        "--memory-reserve-gib=8",
        "--prefill=2048",
    ]
    .map(String::from);
    let prepare = |limit| {
        let host = HostMemory {
            mem_total_kb: Some(128 << 20),
            mem_available_kb: None,
            hard_cap_kb: Some(limit),
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        crate::cli::zero_config::prepare_serve_with(&args, None, &host, &Default::default(), &Default::default())
    };
    let file = draft.0.join("model.safetensors");
    // One 416 MiB target pool, eight 832 KiB overflow pages and eight 513-entry device tables.
    for (dtype, bits, limit) in [
        ("BF16", 16, 35_946_301),
        ("F32", 16, 35_946_301),
        ("F16", 16, 35_946_301),
        ("BF16", 8, 33_451_519),
        ("BF16", 6, 32_827_519),
        ("F16", 4, 32_203_519),
        ("BF16", 3, 31_891_519),
    ] {
        let f = muse_pack(&file, dtype, bits);
        prepare(limit).unwrap();
        assert!(prepare(limit - 1).is_err(), "{dtype}/{bits}: one KiB short");
        f.set_len(f.metadata().unwrap().len() - 1).unwrap();
        assert!(prepare(128 << 20).is_err(), "truncated draft payload");
    }
}
