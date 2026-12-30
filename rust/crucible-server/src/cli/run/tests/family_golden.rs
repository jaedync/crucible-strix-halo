//! Pins how main() starts or refuses each [`FamilyId`].
use super::super::super::uma_fit::{HostMemory, MemoryClass};
use super::*;
use crate::testkit::{assert_digests, TestDir};

#[test]
fn paged_stream_hints_keep_the_same_pool_and_never_limit_sessions() {
    use crate::cli::zero_config::prepare_serve_with;
    let host = HostMemory {
        mem_total_kb: Some(128 << 20), mem_available_kb: Some(120 << 20), hard_cap_kb: None,
        kfd_gfx: vec![], class: MemoryClass::Full128G,
    };
    for (family, max_width) in [
        (FamilyId::Qwen4Moe, 16), (FamilyId::Qwen4Dense, 16), (FamilyId::FlashNext, 16),
        (FamilyId::Glm, 8), (FamilyId::DeepseekV41, 8), (FamilyId::Hy4Flash, 16),
        (FamilyId::Inkling, 8), (FamilyId::MuseGlimmer, 8),
    ] {
        let dir = TestDir::checkpoint("paged-hint", family);
        if family == FamilyId::Hy4Flash {
            dir.write("ngram_embedding.safetensors", "k4");
        } else {
            dir.write("model.safetensors.index.json", r#"{"metadata":{"total_size":23622320128}}"#);
        }
        for auto in [true, false] {
            let start = |extra: &[&str]| {
                let mut argv = ["crucible", dir.0.to_str().unwrap(), "--no-vision", "--ctx=262144"]
                    .map(String::from).to_vec();
                argv.extend(extra.iter().map(|s| s.to_string()));
                if auto {
                    argv.push("--offline".into());
                    let prep = prepare_serve_with(&argv, None, &host, &Default::default(), &Default::default()).unwrap();
                    assert!(!prep.notes.join(" ").contains("--streams"), "{:?}", prep.notes);
                    argv = prep.argv;
                }
                let mut spy = SpyStartup::new(argv).with_host_memory(host.clone());
                assert_eq!(main(&mut spy), Flow::Return(0), "{family:?} {:?}: {}", spy.argv, spy.stderr);
                assert_eq!(spy.backend_paged_kv_pool, Some(true));
                assert_eq!(spy.backend_context, Some(262_144));
                assert!(!spy.stderr.contains("Sessions:"), "{}", spy.stderr);
                assert!(spy.stderr.contains("262,144") && spy.stderr.contains("KV pool"), "{}", spy.stderr);
                let flags = spy.identity_flags.unwrap();
                for key in ["streams", "short_streams", "short_ctx", "slot_resume", "slot_checkpoints"] {
                    assert!(flags.get(key).is_none(), "{family:?}: {key} in {flags:?}");
                }
                let width = spy.backend_step_width.unwrap();
                assert!((1..=max_width).contains(&width), "{family:?}: {width}");
                width
            };
            let default = start(&[]);
            assert_eq!(start(&["--streams", "17"]), default);
            assert_eq!(start(&["--streams=1", "--streams=9223372036854775808"]), default);
            assert_eq!(start(&["--streams=8_192", "--streams=2"]), 2);
            assert_eq!(start(&["--streams", &max_width.to_string()]), max_width);
        }
    }
}

#[test]
fn bf16_paged_controls_reach_the_batch_backend_and_replay_needs_checkpoint_space() {
    for family in [FamilyId::Inkling, FamilyId::MuseGlimmer] {
        let dir = TestDir::checkpoint("bf16-paged", family);
        let argv = [
            "crucible", dir.0.to_str().unwrap(), "--no-update-check", "--conversation-cache-mib=1024",
            "--host-reserve-mib=8192", "--state-dir=states", "--kv-min-segments=3",
            "--kv-idle-shrink-seconds=15", "--kv-cold-max-idle-seconds=120", "--streams=9",
        ];
        let mut zero = argv;
        zero[3] = "--conversation-cache-mib=0";
        let mut disabled = SpyStartup::new(zero.map(String::from).to_vec());
        assert_eq!(main(&mut disabled), Flow::Exit(2), "{family:?}: {}", disabled.stderr);
        assert!(disabled.stderr.contains("--state-dir"));
        let mut spy = SpyStartup::new(argv.map(String::from).to_vec());
        assert_eq!(main(&mut spy), Flow::Return(0), "{family:?}: {}", spy.stderr);
        assert_eq!(spy.backend_paged_kv_pool, Some(true));
        assert_eq!(spy.backend_session_replay, Some(true));
        assert_eq!(spy.backend_step_width, Some(1));
        for pair in [
            ["--kv-min-segments", "3"], ["--kv-idle-shrink-seconds", "15"], ["--kv-cold-max-idle-seconds", "120"],
        ] {
            assert!(spy.engine_options.windows(2).any(|w| w == pair), "{:?}", spy.engine_options);
        }
    }
}

#[test]
fn bf16_paged_auto_fit_keeps_a_checkpoint_when_disk_state_is_requested() {
    let dir = TestDir::checkpoint("bf16-replay", FamilyId::Inkling);
    dir.write("model.safetensors.index.json", r#"{"metadata":{"total_size":15032385536}}"#);
    let host = HostMemory {
        mem_total_kb: Some(128 << 20), mem_available_kb: None, hard_cap_kb: Some(25 << 20),
        kfd_gfx: vec![], class: MemoryClass::Full128G,
    };
    let argv = ["crucible", "--offline", dir.0.to_str().unwrap(), "--memory-reserve-gib=1",
        "--state-dir=states", "--prefill=128"].map(String::from);
    let prepared = super::super::super::zero_config::prepare_serve_with(
        &argv, None, &host, &Default::default(), &Default::default(),
    ).unwrap();
    let mut spy = SpyStartup::new(prepared.argv).with_host_memory(host);
    assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
    assert!(spy.cache_mib.is_some_and(|mib| mib > 0));
    assert_eq!(spy.backend_session_replay, Some(true));
}

#[test]
fn nano_tree_hint_respects_engine_width_without_limiting_request_count() {
    let parser = super::super::super::options::parser("crucible", "test", 80);
    for (tree, hint, expected) in [(false, 16, Some(16)), (false, 17, None), (true, 8, Some(8)), (true, 9, None)] {
        let mut argv = vec!["model".into(), format!("--streams={hint}")];
        if tree { argv.push("--dflash-tree".into()); }
        let mut args = Args(parser.parse_args(&argv).unwrap());
        assert_eq!(args.normalize_streams(FamilyId::NemoChonk, false), Ok(expected.is_none()));
        assert_eq!(args.int("streams"), expected);
    }
}

#[test]
fn static_stream_counts_stay_bounded() {
    let short = ["--short-streams", "1", "--short-ctx", "32768"];
    for (family, extra, adapter) in [
        (FamilyId::Qwen4Moe, &short[..], false), (FamilyId::FlashNext, &[][..], true),
    ] {
        let dir = TestDir::checkpoint("static-count", family);
        let mut argv = ["crucible", dir.0.to_str().unwrap(), "--streams=17"].map(String::from).to_vec();
        argv.extend(extra.iter().map(|s| s.to_string()));
        let mut spy = SpyStartup::new(argv);
        if adapter { spy = spy.with_env("CRUCIBLE_LOOP_ADAPTER", "1"); }
        assert_eq!(main(&mut spy), Flow::Exit(2), "{family:?}: {}", spy.stderr);
        assert!(spy.stderr.contains("--streams"), "{}", spy.stderr);
    }
    let spy = startup_options(&["--streams", "2", "--short-streams", "1", "--short-ctx", "32768"], &[]);
    assert!(spy.stderr.contains("Sessions: 2 of 262,144 tokens"), "{}", spy.stderr);
    assert!(matches!(spy.identity_flags.unwrap().get("streams"), Some(Value::Int(2))));
}

#[test]
fn hy4flash_routes_sidecars_and_checks_final_pool() {
    let dir = TestDir::new("hy41-serve");
    dir.write("config.json", include_str!("../../../../../../tests/hy4flash/config.json"));
    dir.write("ngram_embedding.safetensors", "k4");
    for shard in [1, 40, 72, 102] {
        dir.write(&format!("model-{shard:05}-of-00132.safetensors"), "bf16");
    }
    let file = dir.0.join("draft.safetensors");
    let header = r#"{"model.dfly_layers.mtp_fusion.eh_proj.weight":{"dtype":"BF16","data_offsets":[0,1704230480]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    std::fs::write(&file, &bytes).unwrap();
    std::fs::OpenOptions::new().write(true).open(&file).unwrap()
        .set_len(bytes.len() as u64 + memory_fit::hy4flash::BF16_DRAFT).unwrap();
    let output = start(&dir, &["--streams", "16", "--ctx", "1048576", "--kv-pool-tokens", "1048576",
        "--kv-pages-per-segment", "512", "--mtp", file.to_str().unwrap(), "--engram-dir", dir.0.to_str().unwrap(),
        "--fit", "off", "--vision"]);
    assert!(output.contains("Return(0)"), "{output}");
    assert!(output.contains("Hy4Flash") && output.contains("crucible-hy4flash"), "{output}");
    assert!(output.matches(r#""--mtp", "DIR/draft.safetensors""#).count() >= 2, "{output}");
    assert!(output.contains(r#"Some("hy4")"#), "{output}");
    let shared = start(&dir, &["--streams", "16", "--ctx", "262144"]);
    assert!(shared.contains("Return(0)"), "{shared}");
    let pooled = start(&dir, &["--streams=1", "--ctx=262144", "--kv-pool-tokens=1048576"]);
    assert!(pooled.contains(r#""--kv-pool-tokens", "1048576""#), "{pooled}");
    for flags in [["--kv-pages-per-segment", "3"], ["--kv-pages-per-segment", "2048"],
                  ["--mtp", "absent"], ["--engram-dir", "absent"], ["--hy4-engram", "absent"]] {
        assert!(start(&dir, &flags).contains("no start"), "{flags:?}");
    }
    dir.write("config.json", r#"{"model_type":"hy_v4_flash"}"#);
    for flag in ["--mtp", "--engram-dir", "--kv-pages-per-segment", "--kv-pool-tokens", "--kv-tier"] {
        assert!(start(&dir, &[flag, if flag == "--kv-tier" { "bf16" } else { "256" }]).contains("no start"));
    }
}

const FLAGS: [&[&str]; 24] = [
    &[],
    &["--vision"],
    &["--no-vision"],
    &["--mtp-window", "0"],
    &["--mtp-window", "16"],
    &["--prefill", "4096"],
    &["--prefill", "8192", "--moe-top-k", "4"],
    &["--streams", "1", "--conversation-cache-mib", "0"],
    &["--streams", "2"],
    &["--conversation-cache-mib", "64", "--streams", "1"],
    &["--draft-blocks", "2", "--streams", "1", "--conversation-cache-mib", "0"],
    &["--hy4-view", "k6-compact"],
    &["--hy4-engram", "/absent"],
    &["--trunk", "/absent"],
    &["--draft-overlay", "/absent"],
    &["--draft-overlay-sha256", "ab"],
    &["--serial"],
    &["--dflash", "/absent"],
    &["--serial", "--dflash", "/absent"],
    &["--ablate", "/absent"],
    &["--lora", "/absent"],
    &["--kv-cache-dtype", "q8"],
    &["--vision-max-pixels", "1000000", "--vision"],
    &["--dsv41-expert-trace"],
];

/// The NemoChonk start reads the free memory of the test machine, so only the refusals before that step are stable.
const NEMOCHONK_REFUSED: [&str; 7] = [
    "--hy4-view", "--hy4-engram", "--trunk", "--draft-overlay", "--draft-overlay-sha256", "--serial", "--lora",
];

fn start(dir: &TestDir, flags: &[&str]) -> String {
    let mut argv = vec!["crucible".to_string(), dir.0.to_string_lossy().into_owned(), "--no-update-check".into()];
    argv.extend(flags.iter().map(|flag| flag.to_string()));
    let mut spy = SpyStartup::new(argv).with_host_memory(HostMemory {
        mem_total_kb: Some(125 << 20),
        mem_available_kb: Some(122 << 20),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    });
    let flow = main(&mut spy);
    let mut out = format!(
        "{flags:?}: {flow:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}\n",
        spy.engine_options, spy.vision_family, spy.vision_max_pixels, spy.service_has_vision, spy.service_max_body_mib,
        spy.cache_mib, spy.backend_paged_kv_pool, spy.service_extend_tool_tails
    );
    // Leave out the version and the usage text, which change with each release and each new option.
    for line in spy.stderr.lines().filter(|line| line.starts_with("crucible")) {
        out += &format!("  {line}\n");
    }
    out += &format!("  {}\n", family_start(&spy.argv.clone()));
    dir.redact(&out)
}

/// The options that hy4_start fills in from the family.
fn family_start(argv: &[String]) -> String {
    let mut spy = SpyStartup::new(argv.to_vec());
    let parser = super::super::super::options::parser("crucible", "test", 80);
    let mut args = Args(parser.parse_args(&argv[1..]).unwrap());
    let mut m = Main { s: &mut spy, parser };
    let Ok(family) = hy4_start(&mut m, &mut args) else { return "no start".into() };
    let engine = args.str("engine").unwrap_or_default();
    format!(
        "{:?} {:?} {} engine {:?} model {:?} mtp {:?} prefill {:?} streams {:?} ctx {:?}",
        family.model, family.hy4_engine_options, family.native_positions, engine.rsplit('/').next(),
        args.str("model_name"), args.int("mtp_window"), args.int("prefill"), args.int("streams"), args.int("ctx")
    )
}

fn lines(family: FamilyId) -> String {
    let mut out = String::new();
    for pack in [false, true] {
        let dir = TestDir::checkpoint(&format!("start-{pack}"), family);
        dir.write("model.safetensors.index.json", r#"{"metadata": {"total_size": 23622320128}, "weight_map": {}}"#);
        if family == FamilyId::Hy4Flash {
            dir.write("ngram_embedding.safetensors", "k4");
        }
        dir.write("vision_k6.safetensors", "x");
        dir.write("generation_config.json", r#"{"temperature": 0.9, "top_p": 1}"#);
        if pack {
            // A K4-MC pack holds the config of each view.
            dir.write("crucible_pack.json", r#"{"format": "hy4-exl3-mc"}"#);
            let config = std::fs::read_to_string(dir.0.join("config.json")).unwrap_or_default();
            dir.write("config.k8.json", &config);
        }
        for flags in FLAGS {
            if family != FamilyId::NemoChonk || flags.first().is_some_and(|f| NEMOCHONK_REFUSED.contains(f)) {
                out += &format!("{pack} {}", start(&dir, flags));
            }
        }
    }
    out
}

const GOLDEN: &[(&str, &str)] = &[
    ("NemoChonk", "a370775ed754347e"),
    ("DeepseekV41", "ca633fc6dceedfaf"),
    ("Glm", "2fb320e2ce7ee94a"),
    ("Inkling", "805e585507456ffd"),
    ("MuseGlimmer", "4c9a4c1fa056d90a"),
    ("Hy4Flash", "4b07a6821c39ca41"),
    ("Hy4", "ca3f5fbab8c5c196"),
    ("Qwen4Dense", "0eea6a222747ff13"),
    ("Qwen4Moe", "ab4ca02d319c0e37"),
    ("FlashNext", "5d7b946b02fdffa4"),
    ("Unknown", "a9b864c5dde4b97a"),
];

#[test]
fn every_family_keeps_its_start_options_and_refusals() {
    let sections: Vec<_> = FamilyId::ALL.into_iter().map(|family| (format!("{family:?}"), lines(family))).collect();
    assert_digests("start", GOLDEN, &sections);
}
