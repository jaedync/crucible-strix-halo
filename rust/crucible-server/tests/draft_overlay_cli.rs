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

    // Non-NemoChonk family rejected.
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
        .expect("spawn non-nemochonk");
    assert_eq!(fam_out.status.code(), Some(2));
    let fam_err = String::from_utf8_lossy(&fam_out.stderr);
    assert!(fam_err.contains("--draft-overlay is only supported for NemoChonk checkpoints"), "{fam_err}");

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
}
