//! Pins how main() starts or refuses each [`FamilyId`].
use super::super::super::uma_fit::{HostMemory, MemoryClass};
use super::*;
use crate::testkit::{assert_digests, TestDir};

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
    ("MuseGlimmer", "6e1ff125d56f2f97"),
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
