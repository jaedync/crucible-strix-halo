//! CLI wiring and fail-closed validation tests for `--trunk <dir>` (the NemoChonk full-k54 sidecar).
use crucible_server::cli::argparse::Arg;
use crucible_server::cli::nemochonk::{trunk_fault, TRUNK_FILES};
use crucible_server::cli::options::parser;
use crucible_server::cli::zero_config::scan_serve_argv;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("crucible_trunk_cli_{tag}_{}_{id}", std::process::id()));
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

fn trunk(root: &Path) -> PathBuf {
    let dir = root.join("full-k54");
    fs::create_dir_all(&dir).unwrap();
    for name in TRUNK_FILES {
        fs::write(dir.join(name), b"placeholder").unwrap();
    }
    dir
}

/// Run a serve command and return (exit code, stderr).
fn serve(bin: &str, exact: Option<&str>, args: &[&str]) -> (Option<i32>, String) {
    let mut cmd = Command::new(bin);
    cmd.arg("serve").args(args).env_remove("CRUCIBLE_NEMO_TRUNK").env_remove("CRUCIBLE_EXACT");
    if let Some(v) = exact {
        cmd.env("CRUCIBLE_EXACT", v);
    }
    let out = cmd.output().expect("spawn serve");
    (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
fn parser_and_zero_config_accept_the_flag() {
    let p = parser("crucible-server", "0.54.0", 80);
    assert!(matches!(p.parse_args(&["/ckpt".into()]).expect("default").get("trunk"), Some(Arg::None)));
    let parsed = p.parse_args(&["/ckpt".into(), "--trunk".into(), "/side/full-k54".into()]).expect("trunk");
    assert_eq!(parsed.get("trunk").and_then(Arg::str), Some("/side/full-k54"));
    for (argv, at) in [
        (vec!["crucible", "--trunk", "/side/full-k54", "/models/nemochonk"], 3),
        (vec!["crucible", "--trunk=/side/full-k54", "/models/nemochonk"], 2),
    ] {
        let argv: Vec<String> = argv.into_iter().map(String::from).collect();
        let (filtered, ckpt, _) = scan_serve_argv(&argv);
        assert_eq!(ckpt, Some(at));
        assert_eq!(filtered[at], "/models/nemochonk");
    }
}

#[test]
fn a_trunk_folder_needs_both_files() {
    let s = Scratch::new("fault");
    let dir = trunk(&s.0);
    assert_eq!(trunk_fault(&dir), None);
    for name in TRUNK_FILES {
        let held = fs::read(dir.join(name)).unwrap();
        fs::write(dir.join(name), b"").unwrap();
        assert!(trunk_fault(&dir).unwrap().contains(name), "empty {name}");
        fs::remove_file(dir.join(name)).unwrap();
        assert!(trunk_fault(&dir).unwrap().contains(name), "missing {name}");
        fs::write(dir.join(name), held).unwrap();
    }
    assert!(trunk_fault(&s.0.join("absent")).unwrap().contains("existing directory"));
    assert!(trunk_fault(&dir.join(TRUNK_FILES[0])).unwrap().contains("existing directory"));
}

#[test]
fn a_wrong_folder_family_or_mode_stops_before_the_engine() {
    let s = Scratch::new("reject");
    let good = trunk(&s.0);
    let qwen = s.0.join("qwen4");
    fs::create_dir_all(&qwen).unwrap();
    fs::write(qwen.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    let nemo = s.0.join("nemochonk");
    fs::create_dir_all(&nemo).unwrap();
    fs::write(
        nemo.join("params.json"),
        r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},"moe":{"num_experts":512},"converted":{"PackMxfp4RoutedExperts":true}}"#,
    )
    .unwrap();
    fs::write(nemo.join("tekken.json"), r#"{"config":{"default_vocab_size":262144},"vocab":[],"special_tokens":[]}"#)
        .unwrap();
    fs::write(nemo.join("consolidated.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();

    let bin = env!("CARGO_BIN_EXE_crucible-server");
    let (good, qwen, nemo) = (good.to_str().unwrap(), qwen.to_str().unwrap(), nemo.to_str().unwrap());
    let absent = s.0.join("absent");
    let absent = absent.to_str().unwrap();
    for (ckpt, dir, exact, want) in [
        (qwen, good, None, "--trunk is only supported for NemoChonk checkpoints"),
        (nemo, absent, None, "--trunk must be an existing directory"),
        (nemo, nemo, None, "trunk.safetensors"),
        (nemo, good, Some("1"), "--trunk needs CRUCIBLE_EXACT=0"),
    ] {
        let (code, err) = serve(bin, exact, &[ckpt, "--no-update-check", "--no-vision", "--trunk", dir]);
        assert_eq!(code, Some(2), "{want}: {err}");
        assert!(err.contains(want), "{want}: {err}");
    }
}

#[test]
fn an_alias_with_a_wrong_trunk_stops_before_the_download() {
    let s = Scratch::new("alias");
    let good = trunk(&s.0);
    let absent = s.0.join("absent");
    let (good, absent) = (good.to_str().unwrap(), absent.to_str().unwrap());
    let long = "x".repeat(4097);
    let bin = env!("CARGO_BIN_EXE_crucible");
    for (alias, dir, exact, want) in [
        ("qwen4", good, "0", "--trunk is only supported for NemoChonk"),
        ("nemochonk", absent, "0", "--trunk must be an existing directory"),
        ("nemochonk", good, "1", "--trunk needs CRUCIBLE_EXACT=0"),
        ("nemochonk", long.as_str(), "0", "--trunk must be a valid directory path"),
        ("nemochonk", "a\nb", "0", "--trunk must be a valid directory path"),
        ("nemochonk", "", "0", "has no trunk.safetensors"),
    ] {
        let hub = s.0.join("hub");
        let out = Command::new(bin)
            .args(["serve", alias, "--no-update-check", "--offline", "--trunk", dir])
            .env("HF_HUB_CACHE", &hub)
            .env("CRUCIBLE_EXACT", exact)
            .current_dir(&s.0)
            .output()
            .expect("spawn crucible");
        let err = String::from_utf8_lossy(&out.stderr);
        assert_ne!(out.status.code(), Some(0));
        assert!(err.contains(want), "{alias}: {err}");
        assert!(!hub.exists(), "{alias}: no cache folder");
    }
}
