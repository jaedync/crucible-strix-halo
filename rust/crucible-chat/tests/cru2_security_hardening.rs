//! Wave 2 PR-CRU-2 regression tests for `crucible-chat`:
//! - `CRU-C1`: empty special/added-token rejection and longest-first special-token matching.
//! - `CRU-H2`: VTF-09 FIFO-safe bounded file guards and `.tiktoken` `vocab_file` path traversal rejection.
//! - `CRU-H6`: `tojson(indent=...)` cap, `minijinja` fuel limit, and non-quadratic `unique` filter.

use base64::Engine as _;
use crucible_chat::content::ContentEncoder;
use crucible_chat::deepseekv41::{
    self, DeepseekV41Tokenizer, ASSISTANT, BOS, DSML, EOS, IMAGE, PAD, REMINDER, SYSTEM, THINK_END, THINK_OPEN, USER,
};
use crucible_chat::nemochonk;
use crucible_chat::pyjson;
use crucible_chat::template::{ChatTemplate, RenderOptions};
use crucible_chat::tiktoken::{load_ranks, Tiktoken};
use crucible_chat::tokenizer::{
    find_tiktoken_vocab, HfPair, SegmentTokenizer, QWEN4_PAT_STR, REQUIRED_SPECIAL_IDS,
};
use crucible_chat::{Dict, Error, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("crucible-cru2-chat-{tag}-{}-{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn minimal_tiktoken_vocab() -> String {
    let mut lines = Vec::new();
    for b in 0u8..=255u8 {
        let enc = base64::engine::general_purpose::STANDARD.encode([b]);
        lines.push(format!("{enc} {b}"));
    }
    lines.push(format!("{} 300", base64::engine::general_purpose::STANDARD.encode(b"hello")));
    lines.join("\n")
}

fn minimal_hf_json(added_pairs: &[(&str, u32)]) -> String {
    let mut vocab = Dict::new();
    vocab.insert("hello".into(), Value::Int(10));
    vocab.insert(" ".into(), Value::Int(11));
    vocab.insert("world".into(), Value::Int(12));
    for &(tok, id) in added_pairs {
        vocab.insert(tok.into(), Value::Int(i64::from(id)));
    }
    let added: Vec<String> = added_pairs
        .iter()
        .map(|(tok, id)| {
            let escaped = pyjson::dumps(&Value::str(*tok));
            format!(
                r#"{{"id":{id},"content":{escaped},"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#
            )
        })
        .collect();
    format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{}],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{{"type":"Fuse"}},"model":{{"type":"WordLevel","vocab":{},"unk_token":"hello"}}}}"#,
        added.join(","),
        pyjson::dumps(&Value::Dict(vocab))
    )
}

#[cfg(unix)]
fn run_without_blocking_on_fifo<T: Send + 'static>(label: &str, fifo: &Path, f: impl FnOnce() -> T + Send + 'static) -> T {
    use std::os::unix::fs::OpenOptionsExt;
    use std::process::Command;
    use std::sync::mpsc;
    use std::time::Duration;

    #[cfg(target_os = "macos")]
    const NONBLOCK: i32 = 0x0004;
    #[cfg(not(target_os = "macos"))]
    const NONBLOCK: i32 = 0x0800;

    let status = Command::new("mkfifo").arg(fifo).status().expect("mkfifo");
    assert!(status.success(), "mkfifo failed for {label}");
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
            drop(std::fs::OpenOptions::new().write(true).custom_flags(NONBLOCK).open(fifo));
            let _ = handle.join();
            panic!("{label} blocked on FIFO {}", fifo.display());
        }
    }
}

// ============================================================================
// CRU-C1: Empty special/added tokens and longest-first special-token sorting
// ============================================================================

#[test]
fn cru_c1_tiktoken_rejects_empty_special_token() {
    let ranks = load_ranks(&minimal_tiktoken_vocab()).expect("ranks");
    let mut specials = HashMap::new();
    specials.insert(String::new(), 999_999);
    specials.insert("<|im_start|>".to_string(), 248_045);
    let err = Tiktoken::new(ranks, specials, QWEN4_PAT_STR);
    assert!(err.is_err(), "Tiktoken::new must reject empty special token string");
}

#[test]
fn cru_c1_tiktoken_sorts_special_tokens_longest_first() {
    let ranks = load_ranks(&minimal_tiktoken_vocab()).expect("ranks");
    let mut specials = HashMap::new();
    specials.insert("<|im_".to_string(), 999_998);
    specials.insert("<|im_start|>".to_string(), 248_045);
    let tok = Tiktoken::new(ranks, specials, QWEN4_PAT_STR).expect("valid specials");
    let ids = tok.encode("<|im_start|>hello", true).expect("encode");
    assert_eq!(ids, vec![248_045, 300], "longer special token must match before shorter prefix");
}

#[test]
fn cru_c1_qwen4_tiktoken_checkpoint_rejects_empty_and_prefers_longest_special() {
    // 1. Empty added token in tokenizer_config.json must be rejected at load time.
    let dir_empty = temp_dir("qwen4-empty-special");
    std::fs::write(dir_empty.join("vocab.tiktoken"), minimal_tiktoken_vocab()).expect("vocab");
    std::fs::write(
        dir_empty.join("tokenizer_config.json"),
        r#"{"added_tokens_decoder":{"999999":{"content":"","special":true}}}"#,
    )
    .expect("cfg");
    assert!(
        SegmentTokenizer::load(&dir_empty, true).is_err(),
        "Qwen4 .tiktoken checkpoint with empty added_tokens_decoder entry must fail to load"
    );
    let _ = std::fs::remove_dir_all(&dir_empty);

    // 2. Prefix special token "<|im_" must not intercept "<|im_start|>".
    let dir_prefix = temp_dir("qwen4-prefix-special");
    std::fs::write(dir_prefix.join("vocab.tiktoken"), minimal_tiktoken_vocab()).expect("vocab");
    std::fs::write(
        dir_prefix.join("tokenizer_config.json"),
        r#"{"added_tokens_decoder":{"999998":{"content":"<|im_","special":true}}}"#,
    )
    .expect("cfg");
    let tok = SegmentTokenizer::load(&dir_prefix, true).expect("load with prefix token");
    assert_eq!(tok.tokenize_segment("<|im_start|>", true).expect("encode"), vec![248_045]);
    assert_eq!(tok.tokenize_segment("<|im_", true).expect("encode prefix"), vec![999_998]);
    let _ = std::fs::remove_dir_all(&dir_prefix);
}

#[test]
fn cru_c1_hf_segment_deepseek_and_content_encoder_reject_empty_added_token() {
    // 1. SegmentTokenizer::from_hf
    let mut qwen_added: Vec<(&str, u32)> = REQUIRED_SPECIAL_IDS.to_vec();
    qwen_added.push(("", 248_999));
    let qwen_json = minimal_hf_json(&qwen_added);
    let dir = temp_dir("hf-empty-added");
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, &qwen_json).expect("write tokenizer.json");
    assert!(
        SegmentTokenizer::from_hf(&tok_path).is_err(),
        "SegmentTokenizer::from_hf must reject empty added token"
    );
    let _ = std::fs::remove_dir_all(&dir);

    // 2. DeepseekV41Tokenizer::from_json
    let dsv_added = [
        (BOS, 128_000),
        (EOS, 128_001),
        (PAD, 128_002),
        (THINK_OPEN, 128_798),
        (THINK_END, 128_799),
        (SYSTEM, 128_801),
        (USER, 128_802),
        (ASSISTANT, 128_803),
        (DSML, 128_806),
        (REMINDER, 128_810),
        (IMAGE, 129_264),
        ("", 129_265),
    ];
    let dsv_json = minimal_hf_json(&dsv_added);
    assert!(
        DeepseekV41Tokenizer::from_json(&dsv_json).is_err(),
        "DeepseekV41Tokenizer::from_json must reject empty added token"
    );

    // 3. ContentEncoder::new
    assert!(
        ContentEncoder::new(&qwen_json, &[248_046]).is_err(),
        "ContentEncoder::new must reject empty added token"
    );
}

// ============================================================================
// CRU-H2: VTF-09 FIFO-safe bounded reads and vocab_file path traversal guard
// ============================================================================

#[test]
fn cru_h2_find_tiktoken_vocab_rejects_path_traversal_and_oversized_config() {
    let base = temp_dir("tiktoken-traversal");
    let escape = base.join("escape.tiktoken");
    std::fs::write(&escape, minimal_tiktoken_vocab()).expect("write external vocab");
    let sub = base.join("ckpt").join("nested");
    std::fs::create_dir_all(&sub).expect("create nested dir");
    std::fs::write(sub.join("sub.tiktoken"), minimal_tiktoken_vocab()).expect("write nested vocab");
    let ckpt = base.join("ckpt");

    let abs_escape = escape.to_string_lossy().into_owned();
    for bad in ["../escape.tiktoken", abs_escape.as_str(), "nested/sub.tiktoken", r"..\escape.tiktoken"] {
        let cfg = format!(r#"{{"vocab_file":{}}}"#, pyjson::dumps(&Value::str(bad)));
        std::fs::write(ckpt.join("tokenizer_config.json"), cfg).expect("write cfg");
        assert_eq!(
            find_tiktoken_vocab(&ckpt),
            None,
            "find_tiktoken_vocab must reject traversal/non-filename vocab_file {bad:?}"
        );
    }

    // Valid single normal filename in the checkpoint directory still resolves.
    std::fs::write(ckpt.join("custom.tiktoken"), minimal_tiktoken_vocab()).expect("write custom");
    std::fs::write(ckpt.join("tokenizer_config.json"), r#"{"vocab_file":"custom.tiktoken"}"#).expect("write valid cfg");
    assert_eq!(find_tiktoken_vocab(&ckpt), Some(ckpt.join("custom.tiktoken")));

    // Oversized (> 16 MiB) tokenizer_config.json must not be read into memory.
    let big_dir = temp_dir("tiktoken-big-cfg");
    std::fs::write(big_dir.join("custom.tiktoken"), minimal_tiktoken_vocab()).expect("write custom");
    let big_cfg = big_dir.join("tokenizer_config.json");
    let mut f = std::fs::File::create(&big_cfg).expect("create big cfg");
    std::io::Write::write_all(&mut f, br#"{"vocab_file":"custom.tiktoken"}"#).expect("write prefix");
    f.set_len((16 << 20) + 1).expect("sparse extend");
    drop(f);
    assert!(
        SegmentTokenizer::load(&big_dir, true).is_err(),
        "oversized tokenizer_config.json must fail closed in SegmentTokenizer::load"
    );

    let _ = std::fs::remove_dir_all(&base);
    let _ = std::fs::remove_dir_all(&big_dir);
}

#[cfg(unix)]
#[test]
fn cru_h2_is_nano_and_tekken_load_reject_fifo_without_blocking() {
    let base = temp_dir("nano-fifo");

    // 1. is_nano with FIFO params.json + empty regular tekken.json must not block.
    let d1 = base.join("params-fifo");
    std::fs::create_dir_all(&d1).expect("d1");
    std::fs::write(d1.join("tekken.json"), b"").expect("stub tekken");
    let d1c = d1.clone();
    let is_nano_res = run_without_blocking_on_fifo("nemochonk::is_nano(params.json)", &d1.join("params.json"), move || {
        nemochonk::is_nano(&d1c)
    });
    assert!(!is_nano_res, "is_nano must return false on FIFO params.json");

    // 2. Tekken::load with FIFO tekken.json must not block.
    let d2 = base.join("tekken-fifo");
    std::fs::create_dir_all(&d2).expect("d2");
    let d2c = d2.clone();
    let tekken_res = run_without_blocking_on_fifo("nemochonk::Tekken::load(tekken.json)", &d2.join("tekken.json"), move || {
        nemochonk::Tekken::load(&d2c).is_err()
    });
    assert!(tekken_res, "Tekken::load must reject FIFO tekken.json");

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn cru_h2_qwen4_and_deepseekv41_loaders_reject_fifo_and_oversized() {
    let base = temp_dir("tok-fifo-big");

    // 1. HfPair::load on FIFO
    let fifo_hf = base.join("hf-tokenizer.json");
    let p = fifo_hf.clone();
    let hf_err = run_without_blocking_on_fifo("HfPair::load", &fifo_hf, move || HfPair::load(&p).is_err());
    assert!(hf_err, "HfPair::load must reject FIFO");

    // 2. SegmentTokenizer::from_tiktoken on FIFO
    let fifo_tik = base.join("vocab.tiktoken");
    let p = fifo_tik.clone();
    let tik_err = run_without_blocking_on_fifo("SegmentTokenizer::from_tiktoken", &fifo_tik, move || {
        SegmentTokenizer::from_tiktoken(&p, &indexmap::IndexMap::new()).is_err()
    });
    assert!(tik_err, "SegmentTokenizer::from_tiktoken must reject FIFO");

    // 3. DeepseekV41Tokenizer::from_hf on FIFO
    let fifo_dsv = base.join("dsv-tokenizer.json");
    let p = fifo_dsv.clone();
    let dsv_err = run_without_blocking_on_fifo("DeepseekV41Tokenizer::from_hf", &fifo_dsv, move || {
        DeepseekV41Tokenizer::from_hf(&p).is_err()
    });
    assert!(dsv_err, "DeepseekV41Tokenizer::from_hf must reject FIFO");

    // 4. Qwen4 SegmentTokenizer::load with FIFO tokenizer_config.json fails closed without blocking.
    let d_cfg = base.join("qwen-cfg-fifo");
    std::fs::create_dir_all(&d_cfg).expect("d_cfg");
    std::fs::write(d_cfg.join("vocab.tiktoken"), minimal_tiktoken_vocab()).expect("vocab");
    let d_cfg_c = d_cfg.clone();
    let cfg_err = run_without_blocking_on_fifo(
        "SegmentTokenizer::load(tokenizer_config.json FIFO)",
        &d_cfg.join("tokenizer_config.json"),
        move || SegmentTokenizer::load(&d_cfg_c, true).is_err(),
    );
    assert!(cfg_err, "SegmentTokenizer::load must reject FIFO tokenizer_config.json");

    // 5. Sparse > 64 MiB tokenizer.json rejected by HfPair::load, DeepseekV41Tokenizer::from_hf, and marker_ids.
    let d_big = base.join("big-tok");
    std::fs::create_dir_all(&d_big).expect("d_big");
    let big_tok = d_big.join("tokenizer.json");
    let f = std::fs::File::create(&big_tok).expect("create big tok");
    f.set_len((64 << 20) + 1).expect("sparse extend");
    drop(f);
    assert!(HfPair::load(&big_tok).is_err(), "HfPair::load must reject > 64 MiB file");
    assert!(DeepseekV41Tokenizer::from_hf(&big_tok).is_err(), "DeepseekV41Tokenizer::from_hf must reject > 64 MiB file");
    assert_eq!(deepseekv41::marker_ids(&d_big), [-1, -1, -1], "marker_ids must reject > 64 MiB file");

    let _ = std::fs::remove_dir_all(&base);
}

// ============================================================================
// CRU-H6: tojson(indent=...) cap, minijinja fuel limit, and non-quadratic unique
// ============================================================================

#[test]
fn cru_h6_tojson_indent_cap_enforces_zero_to_sixteen() {
    let msgs = vec![Value::Dict(
        [("role".to_string(), Value::str("user")), ("content".to_string(), Value::str("hi"))].into_iter().collect(),
    )];
    let opts = RenderOptions::default();

    // Valid indents 0..=16 continue to work.
    for indent in [0, 2, 16] {
        let src = format!("{{{{ messages | tojson(indent={indent}) }}}}");
        let tpl = ChatTemplate::from_source(&src, false, Dict::new()).expect("compile");
        assert!(tpl.render(&msgs, &opts).is_ok(), "indent={indent} must succeed");
    }

    // Out-of-range indents (< 0 or > 16, including 100 GB OOM attack) must fail closed without allocating.
    for bad in [-1i64, 17, 100_000_000_000] {
        let src = format!("{{{{ messages | tojson(indent={bad}) }}}}");
        let tpl = ChatTemplate::from_source(&src, false, Dict::new()).expect("compile");
        assert!(tpl.render(&msgs, &opts).is_err(), "tojson(indent={bad}) must fail");
    }
}

#[test]
fn cru_h6_template_fuel_stops_tight_loop() {
    let tpl = ChatTemplate::from_source(
        "{% for i in range(4000) %}{% for j in range(4000) %}{% endfor %}{% endfor %}",
        false,
        Dict::new(),
    )
    .expect("compile");
    let err = tpl.render(&[], &RenderOptions::default()).expect_err("tight loop must hit fuel limit");
    match err {
        Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "expected out-of-fuel error, got: {msg}"),
        other => panic!("expected Error::Template for fuel exhaustion, got: {other:?}"),
    }
}

#[test]
fn cru_h6_unique_filter_preserves_python_equality() {
    let tpl_tools = ChatTemplate::from_source(
        "{{ tools | unique | tojson }}|{{ tools | unique(case_sensitive=true) | tojson }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    let Value::List(list) = pyjson::loads(
        r#"[1, 1.0, true, 0, 0.0, -0.0, false, "A", "a", {"a": 1, "b": 2}, {"b": 2, "a": 1}]"#,
    )
    .expect("list") else {
        panic!("expected list");
    };
    let opts = RenderOptions { tools: list, ..RenderOptions::default() };
    let rendered = tpl_tools.render(&[], &opts).expect("render unique");
    assert_eq!(
        rendered,
        r#"[1, 0, "A", {"a": 1, "b": 2}]|[1, 0, "A", "a", {"a": 1, "b": 2}]"#
    );

    // Large distinct list deduplicates in O(N) without quadratic blowup or fuel exhaustion.
    let big_tpl = ChatTemplate::from_source("{{ tools | unique | length }}", false, Dict::new()).expect("compile");
    let big_list: Vec<Value> = (0..15_000).map(|i| Value::str(format!("item-{i}"))).collect();
    let big_opts = RenderOptions { tools: big_list, ..RenderOptions::default() };
    assert_eq!(big_tpl.render(&[], &big_opts).expect("large unique"), "15000");
}

#[test]
fn r1_h1_tojson_rejects_oversized_separators_and_bounds_output() {
    let opts = RenderOptions::default();

    // 1. Separators longer than 16 bytes (including 1 MB separator repro) must be rejected before serialization.
    for src in [
        "{{ [1, 2] | tojson(separators=['                 ', ':']) }}",
        "{{ [1, 2] | tojson(separators=[',', '                 ']) }}",
        "{% set s = ' ' * 1000000 %}{{ range(100000) | tojson(separators=[s, ':']) }}",
    ] {
        let tpl = ChatTemplate::from_source(src, false, Dict::new()).expect("compile");
        assert!(tpl.render(&[], &opts).is_err(), "oversized tojson separator must fail: {src}");
    }

    // 2. Separators at the exact 16-byte cap still work.
    let ok_tpl = ChatTemplate::from_source(
        "{{ {'a': 1, 'b': 2} | tojson(separators=[',               ', ':               ']) }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert!(ok_tpl.render(&[], &opts).is_ok(), "16-byte separators must succeed");

    // 3. Passing a huge iterable as separators must fail quickly via bounded take(3).
    let huge_iter_tpl =
        ChatTemplate::from_source("{{ [1, 2] | tojson(separators=range(100000)) }}", false, Dict::new())
            .expect("compile");
    assert!(huge_iter_tpl.render(&[], &opts).is_err(), "non-2-tuple separator iterable must fail");

    // 4. Valid indent=16 at depth 100 over 22,000 items (~35 MB JSON) exceeds the streaming output byte cap.
    let big_out_src = concat!(
        "{% set ns = namespace(a=range(22000) | list) %}",
        "{% for _ in range(100) %}{% set ns.a = [ns.a] %}{% endfor %}",
        "{{ ns.a | tojson(indent=16) | length }}"
    );
    let big_out_tpl = ChatTemplate::from_source(big_out_src, false, Dict::new()).expect("compile");
    let big_err = big_out_tpl
        .render(&[], &opts)
        .expect_err("tojson output exceeding streaming byte ceiling must fail before full allocation");
    match big_err {
        Error::Template(msg) => {
            assert!(msg.contains("byte limit") || msg.to_lowercase().contains("fuel"), "unexpected err: {msg}");
        }
        other => panic!("expected Error::Template, got: {other:?}"),
    }
}

#[test]
fn r1_h2_from_jinja_meters_dag_expansion_and_caps_nesting_depth() {
    let opts = RenderOptions::default();

    // 1. Deep nesting (200 levels > 128 cap) must return an error instead of recursing unboundedly.
    for tail in [
        "{{ ns.a | tojson }}",
        "{{ [ns.a] | unique | length }}",
        "{{ ns.a }}",
        "{{ {'k': ns.a} | dictsort(by='value') | length }}",
        "{{ [ns.a] | sort | length }}",
    ] {
        let src = format!(
            "{{% set ns = namespace(a=[1]) %}}{{% for _ in range(200) %}}{{% set ns.a = [ns.a] %}}{{% endfor %}}{tail}"
        );
        let tpl = ChatTemplate::from_source(&src, false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("depth 200 must fail closed for {tail}"));
        match err {
            Error::Template(msg) => {
                assert!(msg.contains("nesting depth"), "expected nesting depth error for {tail}, got: {msg}");
            }
            other => panic!("expected Error::Template for {tail}, got: {other:?}"),
        }
    }

    // 2. Doubling DAG (both 18 doublings and the 28-doubling ~536M-leaf repro) must exhaust fuel cleanly.
    for doublings in [18usize, 28] {
        for tail in [
            "{{ ns.a | tojson | length }}",
            "{{ [ns.a] | unique | length }}",
            "{{ ns.a }}",
            "{{ {'k': ns.a} | dictsort(by='value') | length }}",
            "{{ [ns.a] | sort | length }}",
        ] {
            let src = format!(
                "{{% set ns = namespace(a=[1, 1]) %}}{{% for _ in range({doublings}) %}}{{% set ns.a = [ns.a, ns.a] %}}{{% endfor %}}{tail}"
            );
            let tpl = ChatTemplate::from_source(&src, false, Dict::new()).expect("compile");
            let err = tpl
                .render(&[], &opts)
                .expect_err(&format!("DAG ({doublings} doublings) must hit fuel limit for {tail}"));
            match err {
                Error::Template(msg) => {
                    assert!(
                        msg.to_lowercase().contains("fuel"),
                        "expected out-of-fuel for doublings={doublings} {tail}, got: {msg}"
                    );
                }
                other => panic!("expected Error::Template for doublings={doublings} {tail}, got: {other:?}"),
            }
        }
    }
}

#[test]
fn r1_h1_pyjson_dumps_with_limit_enforces_bytes_and_depth() {
    let opts = pyjson::DumpOptions::python(false);
    let val = pyjson::loads(r#"{"a": [1, 2, 3, 4, 5]}"#).expect("parse");
    let exact = pyjson::dumps_with(&val, &opts).expect("dumps");
    assert_eq!(pyjson::dumps_with_limit(&val, &opts, exact.len(), 16).expect("at exact cap"), exact);
    let too_big = pyjson::dumps_with_limit(&val, &opts, exact.len() - 1, 16).expect_err("cap - 1 must fail");
    assert!(too_big.is_output_too_large(), "{too_big:?}");

    let mut deep = Value::Int(1);
    for _ in 0..20 {
        deep = Value::List(vec![deep]);
    }
    let too_deep = pyjson::dumps_with_limit(&deep, &opts, 1024, 16).expect_err("depth 20 > 16 must fail");
    assert!(too_deep.is_too_deep(), "{too_deep:?}");
}
