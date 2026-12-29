//! Wave 2 PR-CRU-2 regression tests for `crucible-server`:
//! - `CRU-H2`: VTF-09 FIFO-safe bounded file guards in `detect_family`, `inspect_dflash`, and `check_snapshot`.
//! - `CRU-M8`: explicit `VisionLayout` dispatch preventing DeepSeek-V4.1 `image_token_id` 10 / 200092 collisions.

use crucible_server::cli::family::{detect_family, FamilyId};
use crucible_server::cli::nemochonk;
use crucible_server::vision::{
    expand_pads, VisionFamily, VisionImage, VisionSettings, DEEPSEEKV41_VISION, MUSE_GLIMMER_VISION, NEMOCHONK_VISION,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("crucible-cru2-srv-{tag}-{}-{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[cfg(unix)]
fn run_without_blocking_on_fifo<T: Send + 'static>(label: &str, fifo: &Path, f: impl FnOnce() -> T + Send + 'static) -> T {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::mpsc;
    use std::time::Duration;

    let cpath = CString::new(fifo.as_os_str().as_bytes()).expect("cstr");
    // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
    assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0, "mkfifo failed for {label}");
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(Duration::from_millis(500)) {
        Ok(v) => {
            let _ = handle.join();
            v
        }
        Err(_) => {
            drop(std::fs::OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(fifo));
            let _ = handle.join();
            panic!("{label} blocked on FIFO {}", fifo.display());
        }
    }
}

#[cfg(unix)]
#[test]
fn cru_h2_detect_family_rejects_fifo_and_oversized_config() {
    let base = temp_dir("detect-family");

    // 1. FIFO config.json must not block detect_family.
    let d1 = base.join("cfg-fifo");
    std::fs::create_dir_all(&d1).expect("d1");
    let d1c = d1.clone();
    let fam = run_without_blocking_on_fifo("detect_family(config.json FIFO)", &d1.join("config.json"), move || {
        detect_family(&d1c)
    });
    assert_eq!(fam, FamilyId::Unknown);

    // 2. FIFO params.json with empty regular tekken.json must not block detect_family.
    let d2 = base.join("params-fifo");
    std::fs::create_dir_all(&d2).expect("d2");
    std::fs::write(d2.join("tekken.json"), b"").expect("tekken");
    let d2c = d2.clone();
    let fam2 = run_without_blocking_on_fifo("detect_family(params.json FIFO)", &d2.join("params.json"), move || {
        detect_family(&d2c)
    });
    assert_eq!(fam2, FamilyId::Unknown);

    // 3. Sparse > 4 MiB config.json fails closed without reading into RAM.
    let d3 = base.join("cfg-big");
    std::fs::create_dir_all(&d3).expect("d3");
    let big_cfg = d3.join("config.json");
    let mut f = std::fs::File::create(&big_cfg).expect("create");
    std::io::Write::write_all(&mut f, br#"{"model_type":"qwen4"}"#).expect("write");
    f.set_len((4 << 20) + 1).expect("sparse extend");
    drop(f);
    assert_eq!(detect_family(&d3), FamilyId::Unknown, "oversized config.json must not be parsed");

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn cru_h2_nemochonk_check_snapshot_and_inspect_dflash_reject_fifo() {
    let base = temp_dir("nemo-fifo");

    // 1. check_snapshot -> check_prefix on FIFO params.json must not block.
    let d1 = base.join("snap-fifo");
    std::fs::create_dir_all(&d1).expect("d1");
    let d1c = d1.clone();
    let res1 = run_without_blocking_on_fifo("nemochonk::check_snapshot(params.json FIFO)", &d1.join("params.json"), move || {
        nemochonk::check_snapshot(&d1c).is_err()
    });
    assert!(res1, "check_snapshot must reject FIFO params.json");

    // 2. inspect_dflash on FIFO config.json must not block.
    let d2 = base.join("dflash-fifo");
    std::fs::create_dir_all(&d2).expect("d2");
    std::fs::write(d2.join("model.safetensors"), b"stub").expect("stub");
    let d2c = d2.clone();
    let res2 = run_without_blocking_on_fifo("nemochonk::inspect_dflash(config.json FIFO)", &d2.join("config.json"), move || {
        nemochonk::inspect_dflash(&d2c).is_err()
    });
    assert!(res2, "inspect_dflash must reject FIFO config.json");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cru_m8_deepseekv41_image_token_id_10_and_200092_do_not_collide_with_nemochonk_or_muse() {
    let img = VisionImage {
        height: 546,
        width: 546,
        rgb: Arc::from(vec![0u8; 546 * 546 * 3]),
        digest: "deadbeef".into(),
        unit: DEEPSEEKV41_VISION.unit,
        row_end: DEEPSEEKV41_VISION.row_end,
        downsample_ratio: DEEPSEEKV41_VISION.downsample_ratio,
    };
    let expected_tokens = img.tokens() as usize;
    assert_eq!(expected_tokens, 184);

    // 1. DeepSeek-V4.1 with image_token_id == 10 (NemoChonk [IMG]) must emit 184 copies of 10, never NemoChonk 12/13.
    let dsv_10 = VisionFamily {
        start: NEMOCHONK_VISION.pad,
        pad: NEMOCHONK_VISION.pad,
        end: NEMOCHONK_VISION.pad,
        ..DEEPSEEKV41_VISION
    };
    let (ids_10, offsets_10) = expand_pads(&[1, 10, 2], std::slice::from_ref(&img), &dsv_10).expect("expand dsv id=10");
    assert_eq!(offsets_10, vec![1]);
    assert_eq!(ids_10.len(), 2 + expected_tokens);
    assert!(
        ids_10[1..1 + expected_tokens].iter().all(|&id| id == 10),
        "DeepSeek-V4.1 with pad=10 must not emit NemoChonk break/end tokens"
    );

    // 2. DeepSeek-V4.1 with image_token_id == 200092 (Muse-Glimmer <|patch|>) must emit 184 copies of 200092
    // without Muse-Glimmer start/end wrapping or Muse-Glimmer VisionSettings capping.
    let dsv_200092 = VisionFamily {
        start: MUSE_GLIMMER_VISION.pad,
        pad: MUSE_GLIMMER_VISION.pad,
        end: MUSE_GLIMMER_VISION.pad,
        ..DEEPSEEKV41_VISION
    };
    let (ids_muse_pad, offsets_muse_pad) =
        expand_pads(&[1, 200092, 2], &[img], &dsv_200092).expect("expand dsv id=200092");
    assert_eq!(offsets_muse_pad, vec![1]);
    assert_eq!(
        ids_muse_pad.len(),
        2 + expected_tokens,
        "DeepSeek-V4.1 with pad=200092 must not add Muse-Glimmer start/end wrapper tokens"
    );
    assert!(ids_muse_pad[1..1 + expected_tokens].iter().all(|&id| id == 200092));

    // 3. VisionSettings round-trip must preserve DeepSeek-V4.1 settings even when pad == 10 or 200092.
    for family in [dsv_10, dsv_200092] {
        let settings = VisionSettings {
            family,
            max_image_tokens: 65_536,
            max_pixels: DEEPSEEKV41_VISION.max_pixels,
            ..VisionSettings::default()
        };
        let restored = VisionSettings::from_value(&settings.to_value()).expect("round-trip");
        assert_eq!(restored, settings, "VisionSettings round-trip must not clamp or reclassify DeepSeek-V4.1");
    }
}

#[test]
fn r1_m1_vision_settings_rejects_positive_downsample_ratio_for_non_deepseek_layout() {
    for layout in ["qwen_grid", "glm_canvas", "pixtral_rows", "muse_patches"] {
        let raw = format!(
            r#"{{"family": {{"layout": "{layout}", "downsample_ratio": 3, "per_image_max_tokens": 16}}}}"#
        );
        let val = crucible_chat::pyjson::loads(&raw).expect("parse json");
        let err = VisionSettings::from_value(&val)
            .expect_err(&format!("positive downsample_ratio must be rejected for layout {layout}"));
        assert!(err.contains("downsample_ratio"), "unexpected error for {layout}: {err}");
    }
}

#[test]
fn r1_m2_vision_read_json_enforces_structural_node_limits() {
    // 1. Pathological dense config.json (> 500,000 nodes) must be rejected by is_hy4.
    let cfg_dir = temp_dir("vision-dense-cfg");
    let mut dense_cfg = String::with_capacity(1_200_000);
    dense_cfg.push_str(r#"{"model_type":"hy_v4_flash","pad":["#);
    for i in 0..260_000 {
        if i > 0 {
            dense_cfg.push(',');
        }
        dense_cfg.push_str("[0]");
    }
    dense_cfg.push_str("]}");
    std::fs::write(cfg_dir.join("config.json"), &dense_cfg).expect("write dense cfg");
    assert!(
        !crucible_server::vision::is_hy4(&cfg_dir),
        "vision::is_hy4 must fail closed on dense JSON exceeding CONFIG_JSON_LIMITS"
    );
    let _ = std::fs::remove_dir_all(&cfg_dir);

    // 2. Pathological dense model.safetensors.index.json (> 1,500,000 nodes) must be rejected by tower_fault.
    let idx_dir = temp_dir("vision-dense-idx");
    let mut dense_idx = String::with_capacity(3_400_000);
    dense_idx.push_str(r#"{"weight_map":{"model.visual.blocks.0.attn.qkv.weight":"a"},"pad":["#);
    for i in 0..800_000 {
        if i > 0 {
            dense_idx.push(',');
        }
        dense_idx.push_str("[0]");
    }
    dense_idx.push_str("]}");
    std::fs::write(idx_dir.join("model.safetensors.index.json"), &dense_idx).expect("write dense idx");
    assert_eq!(
        crucible_server::vision::tower_fault(&idx_dir),
        None,
        "vision::tower_fault must fail closed on dense index JSON exceeding structural limits"
    );
    let _ = std::fs::remove_dir_all(&idx_dir);
}

#[test]
fn r2_l1_vision_settings_rejects_zero_downsample_ratio_for_deepseek_layout() {
    let raw = r#"{"family": {"layout": "deepseek_aligner", "downsample_ratio": 0, "per_image_max_tokens": 0}}"#;
    let val = crucible_chat::pyjson::loads(raw).expect("parse json");
    let err = VisionSettings::from_value(&val)
        .expect_err("deepseek_aligner layout with downsample_ratio=0 must be rejected");
    assert!(err.contains("downsample_ratio"), "unexpected error: {err}");
}
