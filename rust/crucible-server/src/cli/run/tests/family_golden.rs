//! Pins how main() starts or refuses each [`FamilyId`].
use super::super::super::uma_fit::{HostMemory, MemoryClass};
use super::*;
use crate::testkit::{assert_digests, TestDir};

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
    let refused = start(&dir, &["--streams", "16", "--ctx", "262144"]);
    assert!(refused.contains("SSD spill"), "{refused}");
    let parser = super::super::super::options::parser("crucible", "test", 80);
    for slots in ["0", "17"] {
        let error = parser.parse_args(&["model".into(), "--streams".into(), slots.into()]).unwrap_err();
        assert!(error.stderr.contains("invalid choice"));
    }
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
    ("DeepseekV41", "cf1026968bce80d7"),
    ("Glm", "9cc966cc09a2518f"),
    ("Inkling", "a78d04e55e93b8fd"),
    ("MuseGlimmer", "3c427b4a0d517032"),
    ("Hy4Flash", "50da686a24914546"),
    ("Hy4", "e0bd3e332d1a55a4"),
    ("Qwen4Dense", "7887f20feb75bc63"),
    ("Qwen4Moe", "61d8a0db6a0c67f9"),
    ("FlashNext", "db100e47837629a7"),
    ("Unknown", "3d3f9a63f5e05504"),
];

#[test]
fn every_family_keeps_its_start_options_and_refusals() {
    let sections: Vec<_> = FamilyId::ALL.into_iter().map(|family| (format!("{family:?}"), lines(family))).collect();
    assert_digests("start", GOLDEN, &sections);
}
