//! CLI wiring and fail-closed startup tests for `--system-prompt-file <path>`.
use crucible_server::cli::argparse::Arg;
use crucible_server::cli::options::parser;
use crucible_server::cli::zero_config::scan_serve_argv;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("crucible_system_prompt_cli_{tag}_{}_{id}", std::process::id()));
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
fn parser_and_zero_config_accept_the_system_prompt_file() {
    let p = parser("crucible-server", "0.62.0", 80);
    assert!(matches!(p.parse_args(&["/ckpt".into()]).expect("default").get("system_prompt_file"), Some(Arg::None)));

    let parsed = p
        .parse_args(&["/ckpt".into(), "--system-prompt-file".into(), "/prefs/system.txt".into()])
        .expect("system prompt file");
    assert_eq!(parsed.get("system_prompt_file").and_then(Arg::str), Some("/prefs/system.txt"));

    let argv: Vec<String> = ["crucible", "--system-prompt-file", "/prefs/system.txt", "/models/nemochonk"]
        .into_iter()
        .map(String::from)
        .collect();
    let (_, ckpt, _) = scan_serve_argv(&argv);
    assert_eq!(ckpt, Some(3));
}

#[test]
fn cli_rejects_bad_system_prompt_files_before_the_engine_starts() {
    let s = Scratch::new("reject");
    let ckpt = s.0.join("qwen4");
    fs::create_dir_all(&ckpt).unwrap();
    fs::write(ckpt.join("config.json"), r#"{"model_type":"qwen4","max_position_embeddings":262144}"#).unwrap();

    let empty = s.0.join("empty.txt");
    fs::write(&empty, b"").unwrap();
    let blank = s.0.join("blank.txt");
    fs::write(&blank, " \n\t ").unwrap();
    let bad_utf8 = s.0.join("bad.txt");
    fs::write(&bad_utf8, [0xff, 0xfe]).unwrap();
    let big = s.0.join("big.txt");
    fs::write(&big, vec![b'a'; 64 * 1024 + 1]).unwrap();
    let valid = s.0.join("valid.txt");
    fs::write(&valid, b"RULE").unwrap();
    let link = s.0.join("link.txt");
    std::os::unix::fs::symlink(&valid, &link).unwrap();

    let bin = env!("CARGO_BIN_EXE_crucible-server");
    for (name, path) in [
        ("missing", s.0.join("missing.txt")),
        ("directory", s.0.clone()),
        ("empty", empty),
        ("whitespace", blank),
        ("non-utf8", bad_utf8),
        ("oversized", big),
        ("non-regular", PathBuf::from("/dev/null")),
        ("symlink", link),
    ] {
        let out = Command::new(bin)
            .args([
                "serve",
                ckpt.to_str().unwrap(),
                "--no-update-check",
                "--no-vision",
                "--system-prompt-file",
                path.to_str().unwrap(),
            ])
            .output()
            .expect("spawn serve");
        assert_eq!(out.status.code(), Some(2), "{name}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("--system-prompt-file"), "{name}: {err}");
    }
}
