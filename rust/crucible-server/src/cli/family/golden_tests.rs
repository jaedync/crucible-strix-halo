//! Pins what each [`FamilyId`] gives to the scheduler, the catalog, the preflight and the vision settings.
use super::*;
use crate::cli::uma_fit::{HostMemory, MemoryClass};
use crate::cli::{catalog, zero_config};
use crate::sched::family_policy::SchedFamilyPolicy;
use crate::testkit::{assert_digests, TestDir};

const GIB: u64 = 1 << 30;

fn sections(lines: impl Fn(FamilyId) -> String) -> Vec<(String, String)> {
    FamilyId::ALL.into_iter().map(|family| (format!("{family:?}"), lines(family))).collect()
}

fn sched_lines(family: FamilyId) -> String {
    let p = SchedFamilyPolicy::for_family(family);
    let mut out = format!("{:?} {:?} {:?} {:?}\n", p.family, p.single_pass_interleave_cap, p.prefix_admission, p.packed_row_cap);
    let flags = [
        p.forwards_zero_conversation_cache, p.forwards_mtp_window_flag, p.allows_slot_resume_without_replay,
        p.supports_think_moe_override, p.supports_think_moe_start, p.supports_router_bias, p.supports_route_dump,
        p.penalty_prompt_when_thinking, p.think_open_from_model, p.requires_engram_map, p.validates_nano_ready_layout,
        p.uses_reported_decode_rows, p.supports_short_decoder_tail_burst,
    ];
    out += &format!("{flags:?}\n");
    let rows = [None, Some(-1), Some(0), Some(16), Some(128), Some(256), Some(512), Some(1024), Some(2048), Some(4096)];
    for last in [None, Some(0), Some(3), Some(4), Some(7), Some(8)] {
        out += &format!("think {last:?} {:?}\n", p.optional_think_start(last));
    }
    for requested in rows {
        for reported in rows {
            for context in [100, 256, 2048, 3000, 262_144] {
                let got = p.resolve_requested_prefill(requested, reported, context);
                out += &format!("prefill {requested:?} {reported:?} {context} {got:?}\n");
            }
        }
        out += &format!("single {requested:?} {}\n", p.single_pass_interleave(requested));
        for cache in [0, 256] {
            for pool in [false, true] {
                for streams in [1, 4] {
                    for exact in [false, true] {
                        let got = p.prefix_admission_plan(cache, pool, streams, requested, exact);
                        out += &format!("prefix {cache} {pool} {streams} {requested:?} {exact} {got:?}\n");
                    }
                }
            }
        }
    }
    for setting in ["", "24"] {
        for decoders in 0..=16 {
            for slots in [1, 8, 16] {
                out += &format!("cap {setting:?} {decoders} {slots} {}\n", p.pass_row_cap(setting, decoders, slots));
            }
        }
    }
    for vocab in [248_320, 262_144] {
        for layers in [40, 48] {
            for hidden in [2048, 2560] {
                out += &format!("pd {vocab} {layers} {hidden} {}\n", p.supports_pd_geometry(vocab, layers, hidden));
            }
        }
    }
    out
}

const SCHED: &[(&str, &str)] = &[
    ("NemoChonk", "f2a1b3baac791bed"),
    ("DeepseekV41", "d9da58da5b9eb59d"),
    ("Glm", "5b9e1cee92e12f19"),
    ("Inkling", "14fac899c0d28c79"),
    ("MuseGlimmer", "274ae773c7cff5b3"),
    ("Hy4", "ebf094cf79c9884a"),
    ("Qwen4Dense", "7686453c2f041fea"),
    ("Qwen4Moe", "f9bbdd9744097464"),
    ("FlashNext", "83273969e4e5171f"),
    ("Unknown", "60042098f8640aab"),
];

#[test]
fn every_family_keeps_its_scheduler_policy() {
    assert_digests("sched", SCHED, &sections(sched_lines));
}

/// The files that a checkpoint folder can add to its config.
const ASSETS: [&[(&str, &str)]; 12] = [
    &[],
    &[("consolidated-00004-of-00004.safetensors", "x")],
    &[("mtp.safetensors", "x")],
    &[("mtp4.safetensors", "x"), ("vision_k6.safetensors", "x")],
    &[("model.safetensors.index.json", r#"{"weight_map": {"model.mtp.0.x": "a"}}"#)],
    &[("model.safetensors.index.json", r#"{"weight_map": {"model.visual.patch_embed.proj.weight": "a"}}"#)],
    &[("model.safetensors.index.json", r#"{"weight_map": {"model.visual.blocks.0.attn.qkv.weight": "a"}}"#)],
    &[("ngram_embedding.safetensors", "x")],
    &[("external_engram.json", "{}")],
    &[("adapter_model.safetensors", "x")],
    &[("vision_k6.safetensors", "x"), ("ngram_embedding.safetensors", "x"), ("adapter_model.safetensors", "x")],
    &[("config.json", r#"{"model_type": "deepseek_v41", "num_nextn_predict_layers": 0}"#), ("external_engram.json", "{}")],
];

fn catalog_lines(family: FamilyId) -> String {
    let mut out = String::new();
    for assets in ASSETS {
        let dir = TestDir::checkpoint("catalog", family);
        for (name, text) in assets {
            dir.write(name, text);
        }
        out += &format!("{assets:?}: {:?}\n", catalog::detect_checkpoint_family(&dir.0));
        // The list command names a family also for a folder that has another one, or none.
        for name in ["nemochonk", "deepseekv41", "glm5next", "inkling2", "muse_glimmer", "hy4", "qwen4", "flashnext", "other"] {
            out += &format!("  {name}: {:?}\n", catalog::detect_modifiers(&dir.0, name));
        }
    }
    out
}

const CATALOG: &[(&str, &str)] = &[
    ("NemoChonk", "ac9474847c1f10f8"),
    ("DeepseekV41", "71071db2dd1fc460"),
    ("Glm", "763b9fe50be115d3"),
    ("Inkling", "b2fdc6111f8aef6f"),
    ("MuseGlimmer", "7fd3082134ae3da2"),
    ("Hy4", "cfe4eb52ce55821e"),
    ("Qwen4Dense", "ba35dc5338cb3e33"),
    ("Qwen4Moe", "3994a8e5064013be"),
    ("FlashNext", "6ead656cbbc06ea0"),
    ("Unknown", "b1425e43b1b9110b"),
];

#[test]
fn every_family_keeps_its_catalog_modifiers() {
    assert_digests("catalog", CATALOG, &sections(catalog_lines));
}

fn host(total_gib: u64, free_gib: u64, class: MemoryClass) -> HostMemory {
    HostMemory {
        mem_total_kb: Some(total_gib << 20),
        mem_available_kb: Some(free_gib << 20),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class,
    }
}

const PREFLIGHT_FLAGS: [&[&str]; 12] = [
    &[],
    &["--streams", "8", "--ctx", "1048576"],
    &["--streams", "1", "--ctx", "65536"],
    &["--ctx", "2097152"],
    &["--streams", "4", "--short-streams", "4", "--short-ctx", "4096", "--ctx", "32768"],
    &["--streams", "4", "--short-streams", "2", "--short-ctx", "65536", "--ctx", "32768"],
    &["--streams", "4", "--short-streams", "2", "--short-ctx", "8192"],
    &["--conversation-cache-mib", "65536"],
    &["--host-reserve-mib", "30000"],
    &["--vision", "--streams", "8"],
    &["--no-vision", "--mtp-window", "0"],
    &["--prefill", "8192", "--streams", "12", "--no-vision"],
];

fn preflight_lines(family: FamilyId) -> String {
    let mut out = String::new();
    for weights_gib in [0, 22, 75, 112] {
        let dir = TestDir::checkpoint("preflight", family);
        let index = format!(r#"{{"metadata": {{"total_size": {}}}, "weight_map": {{}}}}"#, weights_gib * GIB);
        dir.write("model.safetensors.index.json", &index);
        for host in [
            host(125, 122, MemoryClass::Full128G),
            host(94, 60, MemoryClass::Mid96G),
            host(61, 56, MemoryClass::Low64G),
        ] {
            for flags in PREFLIGHT_FLAGS {
                let mut argv: Vec<String> = ["crucible", "--offline", "--no-auto-mtp"].map(String::from).to_vec();
                argv.push(dir.0.to_string_lossy().into_owned());
                argv.extend(flags.iter().map(|flag| flag.to_string()));
                let hub = Default::default();
                let got = zero_config::prepare_serve_with(&argv, None, &host, &hub, &Default::default());
                let line = format!("{weights_gib} {:?} {flags:?}: {got:?}\n", host.class);
                out += &dir.redact(&line);
            }
        }
    }
    out
}

const PREFLIGHT: &[(&str, &str)] = &[
    ("NemoChonk", "ea44f4ec2dcdc473"),
    ("DeepseekV41", "4a0ee09f0b9c0bb3"),
    ("Glm", "bc7bbdd645f4e1d8"),
    ("Inkling", "18ff7036e07eca16"),
    ("MuseGlimmer", "684d2402cb83c4fc"),
    ("Hy4", "27833f6531502543"),
    ("Qwen4Dense", "2c339d170e90f00d"),
    ("Qwen4Moe", "71fe2fa26d925be0"),
    ("FlashNext", "7dc26f8ed4087097"),
    ("Unknown", "5446a567585ffbd7"),
];

#[test]
fn every_family_keeps_its_preflight_layouts_and_refusals() {
    assert_digests("preflight", PREFLIGHT, &sections(preflight_lines));
}
