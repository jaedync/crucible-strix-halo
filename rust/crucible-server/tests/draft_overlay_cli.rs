//! CLI wiring and fail-closed validation tests for `--draft-overlay <path>` and `--draft-overlay-sha256 <hex>`.
use crucible_server::cli::argparse::Arg;
use crucible_server::cli::options::parser;
use crucible_server::cli::zero_config::scan_serve_argv;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("crucible_draft_overlay_cli_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn parser_and_zero_config_accept_draft_overlay_flags() {
    let p = parser("crucible-server", "0.50.0", 80);

    let default_args = p.parse_args(&["/ckpt".into()]).expect("default");
    assert!(matches!(default_args.get("draft_overlay"), Some(Arg::None)));
    assert!(matches!(default_args.get("draft_overlay_sha256"), Some(Arg::None)));

    let sha = "bf401d55587c730d04a89aadeac1d36f96f7ec5501fdc7395885f8bb63069132";
    let parsed = p
        .parse_args(&[
            "/ckpt".into(),
            "--draft-overlay".into(),
            "/drafters/s125.safetensors".into(),
            "--draft-overlay-sha256".into(),
            sha.into(),
        ])
        .expect("draft overlay flags");
    assert_eq!(parsed.get("draft_overlay").and_then(Arg::str), Some("/drafters/s125.safetensors"));
    assert_eq!(parsed.get("draft_overlay_sha256").and_then(Arg::str), Some(sha));

    let argv = [
        "crucible",
        "--draft-overlay",
        "/drafters/s125.safetensors",
        "--draft-overlay-sha256",
        sha,
        "/models/nemochonk",
    ]
    .map(String::from);
    let (filtered, ckpt_idx, _flags) = scan_serve_argv(&argv);
    assert_eq!(ckpt_idx, Some(5));
    assert_eq!(filtered[5], "/models/nemochonk");

    let argv_eq = [
        "crucible",
        "--draft-overlay=/drafters/s125.safetensors",
        "--draft-overlay-sha256=bf401d55587c730d04a89aadeac1d36f96f7ec5501fdc7395885f8bb63069132",
        "/models/nemochonk",
    ]
    .map(String::from);
    let (filtered_eq, ckpt_idx_eq, _flags_eq) = scan_serve_argv(&argv_eq);
    assert_eq!(ckpt_idx_eq, Some(3));
    assert_eq!(filtered_eq[3], "/models/nemochonk");
}

#[test]
fn cli_rejects_missing_file_orphan_sha_bad_hex_and_non_nemochonk_family() {
    let bin = env!("CARGO_BIN_EXE_crucible-server");
    let s = Scratch::new("validate");
    let overlay = s.0.join("overlay.safetensors");
    fs::write(&overlay, b"placeholder").unwrap();

    let ckpt = s.0.join("qwen4_dense");
    fs::create_dir_all(&ckpt).unwrap();
    fs::write(ckpt.join("config.json"), r#"{"model_type":"qwen4","max_position_embeddings":262144}"#).unwrap();

    // Non-NemoChonk, non-DeepSeek-V4.1 family rejected.
    let fam_out = std::process::Command::new(bin)
        .args([
            "serve",
            ckpt.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay",
            overlay.to_str().unwrap(),
        ])
        .output()
        .expect("spawn non-supported family");
    assert_eq!(fam_out.status.code(), Some(2));
    let fam_err = String::from_utf8_lossy(&fam_out.stderr);
    assert!(
        fam_err.contains("--draft-overlay is only supported for NemoChonk and DeepSeek-V4.1 checkpoints"),
        "{fam_err}"
    );

    // NemoChonk-shaped directory for option validation checks (fails fast before engine launch).
    let nemo = s.0.join("nemochonk");
    fs::create_dir_all(&nemo).unwrap();
    fs::write(
        nemo.join("params.json"),
        r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},"moe":{"num_experts":512},"converted":{"PackMxfp4RoutedExperts":true}}"#,
    )
    .unwrap();
    fs::write(
        nemo.join("tekken.json"),
        r#"{"config":{"default_vocab_size":262144},"vocab":[],"special_tokens":[]}"#,
    )
    .unwrap();
    fs::write(nemo.join("consolidated.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();

    // Missing overlay file -> exit 2.
    let miss_out = std::process::Command::new(bin)
        .args([
            "serve",
            nemo.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay",
            s.0.join("missing.safetensors").to_str().unwrap(),
        ])
        .output()
        .expect("spawn missing file");
    assert_eq!(miss_out.status.code(), Some(2));
    let miss_err = String::from_utf8_lossy(&miss_out.stderr);
    assert!(miss_err.contains("--draft-overlay must be an existing file"), "{miss_err}");

    // Orphan --draft-overlay-sha256 without --draft-overlay -> exit 2.
    let orphan_out = std::process::Command::new(bin)
        .args([
            "serve",
            nemo.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay-sha256",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        ])
        .output()
        .expect("spawn orphan sha");
    assert_eq!(orphan_out.status.code(), Some(2));
    let orphan_err = String::from_utf8_lossy(&orphan_out.stderr);
    assert!(orphan_err.contains("--draft-overlay-sha256 requires --draft-overlay PATH"), "{orphan_err}");

    // Bad hex SHA-256 -> exit 2.
    let badhex_out = std::process::Command::new(bin)
        .args([
            "serve",
            nemo.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay",
            overlay.to_str().unwrap(),
            "--draft-overlay-sha256",
            "not-a-sha256",
        ])
        .output()
        .expect("spawn bad hex");
    assert_eq!(badhex_out.status.code(), Some(2));
    let badhex_err = String::from_utf8_lossy(&badhex_out.stderr);
    assert!(badhex_err.contains("--draft-overlay-sha256 must be 64 hexadecimal characters"), "{badhex_err}");

    // NemoChonk keeps exact-mode refusal for --draft-overlay -> exit 2.
    let nemo_exact = std::process::Command::new(bin)
        .env("CRUCIBLE_EXACT", "1")
        .args([
            "serve",
            nemo.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay",
            overlay.to_str().unwrap(),
        ])
        .output()
        .expect("spawn nemo exact");
    assert_eq!(nemo_exact.status.code(), Some(2));
    let nemo_exact_err = String::from_utf8_lossy(&nemo_exact.stderr);
    assert!(nemo_exact_err.contains("exact"), "{nemo_exact_err}");
}

#[test]
fn deepseek_v41_validates_draft_overlay_preflight_rules() {
    let bin = env!("CARGO_BIN_EXE_crucible-server");
    let s = Scratch::new("dsv41");
    let overlay = s.0.join("overlay.safetensors");
    fs::write(&overlay, b"placeholder").unwrap();

    let dsv41 = s.0.join("deepseek_v41");
    fs::create_dir_all(&dsv41).unwrap();
    fs::write(
        dsv41.join("config.json"),
        r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text","max_position_embeddings":1048576,"num_nextn_predict_layers":3}}"#,
    )
    .unwrap();
    fs::write(dsv41.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();

    // Missing overlay file -> exit 2.
    let miss = std::process::Command::new(bin)
        .args([
            "serve",
            dsv41.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay",
            s.0.join("missing.safetensors").to_str().unwrap(),
        ])
        .output()
        .expect("spawn dsv41 missing");
    assert_eq!(miss.status.code(), Some(2));
    let miss_err = String::from_utf8_lossy(&miss.stderr);
    assert!(miss_err.contains("--draft-overlay must be an existing file"), "{miss_err}");

    // Orphan --draft-overlay-sha256 -> exit 2.
    let orphan = std::process::Command::new(bin)
        .args([
            "serve",
            dsv41.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay-sha256",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        ])
        .output()
        .expect("spawn dsv41 orphan sha");
    assert_eq!(orphan.status.code(), Some(2));
    let orphan_err = String::from_utf8_lossy(&orphan.stderr);
    assert!(orphan_err.contains("--draft-overlay-sha256 requires --draft-overlay PATH"), "{orphan_err}");

    // Bad hex SHA-256 -> exit 2.
    let badhex = std::process::Command::new(bin)
        .args([
            "serve",
            dsv41.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay",
            overlay.to_str().unwrap(),
            "--draft-overlay-sha256",
            "zzzz",
        ])
        .output()
        .expect("spawn dsv41 bad hex");
    assert_eq!(badhex.status.code(), Some(2));
    let badhex_err = String::from_utf8_lossy(&badhex.stderr);
    assert!(badhex_err.contains("--draft-overlay-sha256 must be 64 hexadecimal characters"), "{badhex_err}");

    // --mtp-window 0 disables DSpark -> exit 2.
    let mtp0 = std::process::Command::new(bin)
        .args([
            "serve",
            dsv41.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--mtp-window",
            "0",
            "--draft-overlay",
            overlay.to_str().unwrap(),
        ])
        .output()
        .expect("spawn dsv41 mtp-window 0");
    assert_eq!(mtp0.status.code(), Some(2));
    let mtp0_err = String::from_utf8_lossy(&mtp0.stderr);
    assert!(mtp0_err.contains("--mtp-window 0"), "{mtp0_err}");

    // CRUCIBLE_EXACT=1 allows DeepSeek-V4.1 --draft-overlay (never refuses on exact mode);
    // combining CRUCIBLE_EXACT=1 with --mtp-window 0 still refuses on --mtp-window 0.
    let exact_ok_preflight = std::process::Command::new(bin)
        .env("CRUCIBLE_EXACT", "1")
        .args([
            "serve",
            dsv41.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay",
            overlay.to_str().unwrap(),
            "--draft-overlay-sha256",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        ])
        .output()
        .expect("spawn dsv41 exact");
    let exact_err = String::from_utf8_lossy(&exact_ok_preflight.stderr);
    assert!(
        !exact_err.contains("disabled in exact mode"),
        "DeepSeek-V4.1 --draft-overlay must be allowed under CRUCIBLE_EXACT=1: {exact_err}"
    );
    let exact_mtp0 = std::process::Command::new(bin)
        .env("CRUCIBLE_EXACT", "1")
        .args([
            "serve",
            dsv41.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--mtp-window",
            "0",
            "--draft-overlay",
            overlay.to_str().unwrap(),
        ])
        .output()
        .expect("spawn dsv41 exact mtp-window 0");
    assert_eq!(exact_mtp0.status.code(), Some(2));
    let exact_mtp0_err = String::from_utf8_lossy(&exact_mtp0.stderr);
    assert!(exact_mtp0_err.contains("--mtp-window 0"), "{exact_mtp0_err}");

    // Symlink overlay refused on DeepSeek-V4.1 -> exit 2.
    let link = s.0.join("overlay_link.safetensors");
    std::os::unix::fs::symlink(&overlay, &link).unwrap();
    let sym = std::process::Command::new(bin)
        .args([
            "serve",
            dsv41.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay",
            link.to_str().unwrap(),
        ])
        .output()
        .expect("spawn dsv41 symlink");
    assert_eq!(sym.status.code(), Some(2));
    let sym_err = String::from_utf8_lossy(&sym.stderr);
    assert!(sym_err.contains("symbolic link"), "{sym_err}");

    // Checkpoint without DSpark layers (num_nextn_predict_layers: 0) -> exit 2.
    let no_mtp_ckpt = s.0.join("deepseek_v41_nomtp");
    fs::create_dir_all(&no_mtp_ckpt).unwrap();
    fs::write(
        no_mtp_ckpt.join("config.json"),
        r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text","max_position_embeddings":1048576,"num_nextn_predict_layers":0}}"#,
    )
    .unwrap();
    fs::write(no_mtp_ckpt.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
    let no_mtp = std::process::Command::new(bin)
        .args([
            "serve",
            no_mtp_ckpt.to_str().unwrap(),
            "--no-update-check",
            "--no-vision",
            "--draft-overlay",
            overlay.to_str().unwrap(),
        ])
        .output()
        .expect("spawn dsv41 no-mtp ckpt");
    assert_eq!(no_mtp.status.code(), Some(2));
    let no_mtp_err = String::from_utf8_lossy(&no_mtp.stderr);
    assert!(no_mtp_err.contains("num_nextn_predict_layers"), "{no_mtp_err}");
}
