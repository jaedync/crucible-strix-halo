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

#[test]
fn r2_h1_pycompat_methods_bounded_and_fueled() {
    let opts = RenderOptions::default();

    // 1. str.format width > 65,536 must be rejected before padding allocation.
    let fmt_width = ChatTemplate::from_source(r#"{{ "{:70000}".format("a") | length }}"#, false, Dict::new())
        .expect("compile");
    assert!(fmt_width.render(&[], &opts).is_err(), "str.format width 70000 must be rejected");

    // 2. str.join output exceeding 32 MiB must fail closed before allocating the full buffer.
    let join_big = ChatTemplate::from_source(
        "{% set s = 'a' * 10000 %}{{ ''.join([s] * 4000) | length }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert!(join_big.render(&[], &opts).is_err(), "str.join > 32 MiB must fail");

    // 3. str.join and str.format on an 18-doubling DAG must hit fuel exhaustion.
    for tail in ["{{ ','.join([ns.a]) | length }}", "{{ '{}'.format(ns.a) | length }}"] {
        let src = format!(
            "{{% set ns = namespace(a=[1, 1]) %}}{{% for _ in range(18) %}}{{% set ns.a = [ns.a, ns.a] %}}{{% endfor %}}{tail}"
        );
        let tpl = ChatTemplate::from_source(&src, false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("DAG must exhaust fuel in {tail}"));
        match err {
            Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got: {msg}"),
            other => panic!("expected Error::Template, got: {other:?}"),
        }
    }

    // 4. list.count, str.startswith(tuple), and str.endswith(tuple) must charge fuel per item.
    // First burn ~9.6M of the 10M default fuel budget, leaving ~400K fuel.
    let burn = "{% for _ in range(1600) %}{% for _ in range(2000) %}{% endfor %}{% endfor %}";
    let check_burn = ChatTemplate::from_source(&format!("{burn}ok"), false, Dict::new()).expect("compile");
    assert_eq!(check_burn.render(&[], &opts).expect("burn alone must succeed"), "ok");

    for tail in [
        "{% set xs = range(100000) | list %}{% for _ in range(5) %}{{ xs.count(999999) }}{% endfor %}",
        r#"{{ "a".startswith(["b"] * 600000) }}"#,
        r#"{{ "a".endswith(["b"] * 600000) }}"#,
    ] {
        let tpl = ChatTemplate::from_source(&format!("{burn}{tail}"), false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("{tail} must exhaust remaining fuel"));
        match err {
            Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got: {msg}"),
            other => panic!("expected Error::Template for {tail}, got: {other:?}"),
        }
    }
}

#[test]
fn r2_h2_builtin_filters_and_tests_meter_dag_and_bounds() {
    let opts = RenderOptions::default();

    // 1. All built-in stringifying filters/tests/debug must meter 18-doubling DAG expansion.
    for tail in [
        "{{ [ns.a] | join(',') | length }}",
        "{{ ns.a | pprint | length }}",
        "{{ ns.a | e | length }}",
        "{{ ns.a | escape | length }}",
        "{{ ns.a | safe | length }}",
        r#"{{ "%s" | format(ns.a) | length }}"#,
        "{{ ns.a | lower | length }}",
        "{{ ns.a | upper | length }}",
        "{{ ns.a | title | length }}",
        "{{ ns.a | capitalize | length }}",
        "{{ ns.a | replace('x', 'y') | length }}",
        "{{ ns.a | indent(2) | length }}",
        "{{ ns.a | split(',') | length }}",
        "{{ ns.a | lines | length }}",
        "{{ ns.a is startingwith('x') }}",
        "{{ ns.a is endingwith('x') }}",
        "{{ debug(ns.a) | length }}",
    ] {
        let src = format!(
            "{{% set ns = namespace(a=[1, 1]) %}}{{% for _ in range(18) %}}{{% set ns.a = [ns.a, ns.a] %}}{{% endfor %}}{tail}"
        );
        let tpl = ChatTemplate::from_source(&src, false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("DAG must fail in {tail}"));
        match err {
            Error::Template(msg) => {
                assert!(msg.to_lowercase().contains("fuel"), "expected fuel error for {tail}, got: {msg}");
            }
            other => panic!("expected Error::Template for {tail}, got: {other:?}"),
        }
    }

    // 2. Printf format width > 65,536 and indent width > 65,536 must be rejected before allocation.
    for src in [
        r#"{{ "%70000s" | format("a") | length }}"#,
        r#"{{ "a" | indent(70000, first=true) | length }}"#,
    ] {
        let tpl = ChatTemplate::from_source(src, false, Dict::new()).expect("compile");
        assert!(tpl.render(&[], &opts).is_err(), "oversized width must fail: {src}");
    }
}

#[test]
fn r2_h3_sameas_uses_builtin_object_identity() {
    let opts = RenderOptions::default();
    let tpl = ChatTemplate::from_source(
        "{% set a = [1] %}{% set b = [1] %}{{ a is sameas b }}|{{ a is sameas a }}|{{ false is sameas false }}|{{ 0 is sameas false }}|{{ 1 is sameas 1.0 }}|{{ none is sameas none }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(tpl.render(&[], &opts).expect("render sameas"), "False|True|True|False|False|True");
}

#[test]
fn r2_h4_py_text_streaming_enforces_repr_byte_limit() {
    // 100 references to a 100 KB NUL string expand 4x under py_repr (~40 MB > 32 MiB cap).
    let mut msg = Dict::new();
    msg.insert("role".into(), Value::str("user"));
    msg.insert("content".into(), Value::str("\0".repeat(100_000)));
    let msgs = vec![Value::Dict(msg)];
    let opts = RenderOptions::default();

    let sanity = ChatTemplate::from_source("{{ messages[0].content | length }}", false, Dict::new()).expect("compile");
    assert_eq!(sanity.render(&msgs, &opts).expect("sanity check"), "100000");

    let tpl = ChatTemplate::from_source("{{ ([messages[0].content] * 100) | string | length }}", false, Dict::new())
        .expect("compile");
    let err = tpl.render(&msgs, &opts).expect_err("40 MB py_repr must fail closed at 32 MiB ceiling");
    match err {
        Error::Template(msg) => {
            assert!(msg.contains("byte limit"), "expected byte limit error, got: {msg}");
        }
        other => panic!("expected Error::Template, got: {other:?}"),
    }
}

#[test]
fn r2_m1_sort_meters_comparisons_and_prefolds_keys() {
    let opts = RenderOptions::default();

    // 1. Verify case-insensitive and case-sensitive sort semantics.
    let sem_tpl = ChatTemplate::from_source(
        r#"{{ ["b", "A", "c", "B"] | sort | tojson }}|{{ ["b", "A", "c", "B"] | sort(case_sensitive=true) | tojson }}"#,
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(sem_tpl.render(&[], &opts).expect("sort semantics"), r#"["A", "b", "B", "c"]|["A", "B", "b", "c"]"#);

    // 2. Burn ~9.6M fuel so ~400K remains: enough for from_jinja_fueled on 20,000 ints (~320K),
    // but NOT enough once stable_merge_sort meters ~280K comparisons.
    let burn = "{% for _ in range(1600) %}{% for _ in range(2000) %}{% endfor %}{% endfor %}";
    let check_burn = ChatTemplate::from_source(&format!("{burn}ok"), false, Dict::new()).expect("compile");
    assert_eq!(check_burn.render(&[], &opts).expect("burn alone must succeed"), "ok");

    let tpl = ChatTemplate::from_source(&format!("{burn}{{{{ ([1] * 20000) | sort | length }}}}"), false, Dict::new())
        .expect("compile");
    let err = tpl.render(&[], &opts).expect_err("sort comparisons must consume fuel");
    match err {
        Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got: {msg}"),
        other => panic!("expected Error::Template, got: {other:?}"),
    }

    // 3. Large repeated string sort must exhaust fuel cleanly instead of allocating gigabytes of folded keys.
    let big_str_sort = ChatTemplate::from_source(
        "{% set s = 'A' * 100000 %}{{ ([s] * 4000) | sort | length }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    let big_err = big_str_sort.render(&[], &opts).expect_err("4000x 100KB string sort must exhaust fuel");
    match big_err {
        Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got: {msg}"),
        other => panic!("expected Error::Template, got: {other:?}"),
    }
}

#[test]
fn r2_h1_h2_h3_h4_adversarial_cycles_huge_repros_and_unit_bounds() {
    let opts = RenderOptions::default();

    // 1. Full R2 H1/H2 huge-width and 10 GB join repros fail closed without allocating.
    for src in [
        r#"{{ "{:10000000000}".format("a") | length }}"#,
        r#"{{ "{:0>10000000000}".format("a") | length }}"#,
        r#"{{ "{:.10000000000f}".format(1.0) | length }}"#,
        r#"{{ "%10000000000s" | format("a") | length }}"#,
        r#"{{ "a" | indent(10000000000, first=true) | length }}"#,
        "{% set s = 'a' * 1000000 %}{{ ''.join([s] * 10000) | length }}",
        "{% set s = 'a' * 1000000 %}{{ ([s] * 10000) | join('') | length }}",
        "{% set s = 'a' * 100000 %}{{ s.replace('', 'b' * 1000) | length }}",
        "{% set s = 'a' * 100000 %}{{ s | replace('', 'b' * 1000) | length }}",
    ] {
        let tpl = ChatTemplate::from_source(src, false, Dict::new()).expect("compile");
        assert!(tpl.render(&[], &opts).is_err(), "adversarial huge allocation must fail: {src}");
    }

    // 2. Cyclic Namespace graphs must fail cleanly (nesting depth) on every guarded method, filter, test, and debug,
    // while `is sameas` resolves in O(1) via object identity without recursing.
    let cycle_setup = "{% set ns = namespace() %}{% set ns.a = ns %}";
    let sameas_tpl = ChatTemplate::from_source(
        &format!("{cycle_setup}{{% set ns2 = namespace() %}}{{% set ns2.a = ns2 %}}{{{{ ns is sameas ns }}}}|{{{{ ns is sameas ns2 }}}}"),
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(sameas_tpl.render(&[], &opts).expect("cyclic sameas"), "True|False");

    for tail in [
        "{{ ','.join([ns]) }}",
        "{{ '{}'.format(ns) }}",
        "{{ [ns].count(ns) }}",
        "{{ {'k': 1}.get(ns) }}",
        "{{ [ns] | join(',') }}",
        "{{ [1, 2] | join(ns) }}",
        "{{ ns | pprint }}",
        "{{ ns | e }}",
        "{{ ns | escape }}",
        "{{ ns | safe }}",
        r#"{{ "%s" | format(ns) }}"#,
        "{{ ns | lower }}",
        "{{ ns | upper }}",
        "{{ ns | title }}",
        "{{ ns | capitalize }}",
        "{{ ns | replace('a', 'b') }}",
        "{{ 'abc' | replace(ns, 'b') }}",
        "{{ ns | indent(2) }}",
        "{{ ns | split(',') }}",
        "{{ 'a,b' | split(ns) }}",
        "{{ ns | lines }}",
        "{{ [ns, ns] | min }}",
        "{{ [ns, ns] | max }}",
        "{{ [{'k': ns}] | groupby('k') | length }}",
        "{{ ns is startingwith('x') }}",
        "{{ ns is endingwith('x') }}",
        "{{ ns is eq(ns) }}",
        "{{ ns is ne(ns) }}",
        "{{ debug(ns) }}",
    ] {
        let tpl = ChatTemplate::from_source(&format!("{cycle_setup}{tail}"), false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("cyclic Namespace must fail closed in {tail}"));
        match err {
            Error::Template(msg) => {
                assert!(
                    msg.contains("nesting depth") || msg.to_lowercase().contains("fuel"),
                    "unexpected error for cyclic {tail}: {msg}"
                );
            }
            other => panic!("expected Error::Template for cyclic {tail}, got: {other:?}"),
        }
    }

    // debug() with no arguments must not traverse cyclic Namespace in scope.
    let debug_zero = ChatTemplate::from_source(&format!("{cycle_setup}{{{{ debug() }}}}"), false, Dict::new())
        .expect("compile");
    assert_eq!(debug_zero.render(&[], &opts).expect("debug() with cyclic scope"), "<template state>");

    // 3. 28-doubling DAG (~536M leaves) fails via fuel exhaustion on all guarded methods/filters/tests,
    // and resolves O(1) on `sameas`.
    let dag28 = "{% set ns = namespace(a=[1, 1]) %}{% for _ in range(28) %}{% set ns.a = [ns.a, ns.a] %}{% endfor %}";
    let dag_sameas = ChatTemplate::from_source(&format!("{dag28}{{{{ ns.a is sameas ns.a }}}}"), false, Dict::new())
        .expect("compile");
    assert_eq!(dag_sameas.render(&[], &opts).expect("DAG sameas"), "True");

    for tail in [
        "{{ ','.join([ns.a]) | length }}",
        "{{ '{}'.format(ns.a) | length }}",
        "{{ [ns.a].count(ns.a) }}",
        "{{ [ns.a] | join(',') | length }}",
        "{{ ns.a | pprint | length }}",
        "{{ ns.a | e | length }}",
        r#"{{ "%s" | format(ns.a) | length }}"#,
        "{{ ns.a | lower | length }}",
        "{{ ns.a | replace('x', 'y') | length }}",
        "{{ ns.a is startingwith('x') }}",
    ] {
        let tpl = ChatTemplate::from_source(&format!("{dag28}{tail}"), false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("28-doubling DAG must hit fuel in {tail}"));
        match err {
            Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got for {tail}: {msg}"),
            other => panic!("expected Error::Template for {tail}, got: {other:?}"),
        }
    }

    // 4. Huge chained sequences and 100M repeated lists hit eager chain cap or fuel in count/startswith.
    for src in [
        "{% set ns = namespace(a=[1]) %}{% for _ in range(27) %}{% set ns.a = ns.a | chain(ns.a) %}{% endfor %}{{ ns.a.count(2) }}",
        r#"{% set ns = namespace(a=['b']) %}{% for _ in range(27) %}{% set ns.a = ns.a | chain(ns.a) %}{% endfor %}{{ "a".startswith(ns.a) }}"#,
        r#"{{ "a".startswith(["b"] * 100000000) }}"#,
        r#"{{ "a".endswith(["b"] * 100000000) }}"#,
    ] {
        let tpl = ChatTemplate::from_source(src, false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("huge sequence must fail: {src}"));
        match err {
            Error::Template(msg) => {
                assert!(
                    msg.to_lowercase().contains("fuel") || msg.contains("too large") || msg.contains("chain"),
                    "unexpected error for {src}: {msg}"
                );
            }
            other => panic!("expected Error::Template for {src}, got: {other:?}"),
        }
    }

    // 5. Legitimate formatting, join, replace, indent, split, min/max, and groupby continue working faithfully.
    let valid_tpl = ChatTemplate::from_source(
        concat!(
            r#"{{ "{0}:{name}:{1:04d}".format("k", 7, name="v") }}|"#,
            r#"{{ "%04d:%s" | format(7, "ok") }}|"#,
            r#"{{ "%(k)s" | format({"k": "v"}) }}|"#,
            r#"{{ ", ".join(["a", "b"]) }}|"#,
            r#"{{ [{"n": "x"}, {"n": "y"}] | join("-", attribute="n") }}|"#,
            r#"{{ "a\nb" | indent(2) }}|"#,
            r#"{{ [3, 1, 2] | min }}-{{ [3, 1, 2] | max }}|"#,
            r#"{{ [{"c": "a", "v": 1}, {"c": "A", "v": 2}] | groupby("c") | length }}"#
        ),
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(
        valid_tpl.render(&[], &opts).expect("valid template features"),
        "k:v:0007|0007:ok|v|a, b|x-y|a\n  b|1-3|1"
    );

    // 6. Direct unit tests for streaming qwen4::py_repr_with_limit and py_str_with_limit.
    let val = pyjson::loads(r#"{"a": ["\u0000\u0000", 1, true]}"#).expect("parse");
    let exact = crucible_chat::qwen4::py_repr(&val);
    assert_eq!(crucible_chat::qwen4::py_repr_with_limit(&val, exact.len(), 16).expect("at exact cap"), exact);
    let too_big = crucible_chat::qwen4::py_repr_with_limit(&val, exact.len() - 1, 16).expect_err("cap - 1 must fail");
    assert!(too_big.is_output_too_large(), "{too_big:?}");
    let str_val = Value::str("abcd");
    assert_eq!(crucible_chat::qwen4::py_str_with_limit(&str_val, 4, 16).expect("str exact"), "abcd");
    assert!(crucible_chat::qwen4::py_str_with_limit(&str_val, 3, 16).expect_err("str cap - 1").is_output_too_large());

    let mut deep = Value::Int(1);
    for _ in 0..20 {
        deep = Value::List(vec![deep]);
    }
    let too_deep = crucible_chat::qwen4::py_repr_with_limit(&deep, 4096, 16).expect_err("depth 20 > 16 must fail");
    assert!(too_deep.is_too_deep(), "{too_deep:?}");
}

#[test]
fn r3_h1_printf_format_non_ascii_type_returns_error_without_panic() {
    let opts = RenderOptions::default();
    for src in [r#"{{ "%é" | format("a") }}"#, r#"{{ "%10é" | format("a") }}"#] {
        let tpl = ChatTemplate::from_source(src, false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("non-ASCII printf spec must fail cleanly: {src}"));
        match err {
            Error::Template(msg) => assert!(msg.contains("invalid conversion type"), "unexpected error: {msg}"),
            other => panic!("expected Error::Template, got: {other:?}"),
        }
    }
}

#[test]
fn r3_h2_trim_meters_chars_arg_and_handles_dag_safely() {
    let opts = RenderOptions::default();

    // 1. Passing an 18-doubling DAG as the chars argument of `| trim(...)` must hit fuel exhaustion.
    let dag_src = concat!(
        "{% set ns = namespace(a=[1, 1]) %}",
        "{% for _ in range(18) %}{% set ns.a = [ns.a, ns.a] %}{% endfor %}",
        "{{ 'abc' | trim(ns.a) }}"
    );
    let dag_tpl = ChatTemplate::from_source(dag_src, false, Dict::new()).expect("compile");
    let err = dag_tpl.render(&[], &opts).expect_err("trim(DAG) must exhaust fuel");
    match err {
        Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got: {msg}"),
        other => panic!("expected Error::Template, got: {other:?}"),
    }

    // 2. Large chars set in `| trim(c)` must consume fuel proportional to |chars|.
    // Burn ~9.96M of 10M fuel so ~40K remains; trimming with 1M chars repeated 4 times consumes >60K fuel.
    let burn = "{% for _ in range(1658) %}{% for _ in range(2000) %}{% endfor %}{% endfor %}";
    let check_burn = ChatTemplate::from_source(&format!("{burn}ok"), false, Dict::new()).expect("compile");
    assert_eq!(check_burn.render(&[], &opts).expect("burn alone must succeed"), "ok");

    let trim_src = format!(
        "{burn}{{% set c = 'y' * 1000000 %}}{{% for _ in range(4) %}}{{{{ 'x' | trim(c) }}}}{{% endfor %}}"
    );
    let trim_tpl = ChatTemplate::from_source(&trim_src, false, Dict::new()).expect("compile");
    let trim_err = trim_tpl.render(&[], &opts).expect_err("trim(1M chars) must charge fuel for chars");
    match trim_err {
        Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got: {msg}"),
        other => panic!("expected Error::Template, got: {other:?}"),
    }
}

#[test]
fn r3_h3_chain_eagerly_materializes_and_caps_elements() {
    let opts = RenderOptions::default();

    // 20 doublings of [1] via `| chain` reaches 1,048,576 items (> 250,000 eager cap) instead of lazy MergeSeq.
    let src = concat!(
        "{% set ns = namespace(a=[1]) %}",
        "{% for _ in range(20) %}{% set ns.a = ns.a | chain(ns.a) %}{% endfor %}",
        "{{ ns.a | length }}"
    );
    let tpl = ChatTemplate::from_source(src, false, Dict::new()).expect("compile");
    let err = tpl.render(&[], &opts).expect_err("doubled chain must fail closed at eager element cap");
    match err {
        Error::Template(msg) => {
            assert!(
                msg.contains("chain") || msg.to_lowercase().contains("fuel"),
                "unexpected error for doubled chain: {msg}"
            );
        }
        other => panic!("expected Error::Template, got: {other:?}"),
    }

    // Valid list, iterable, and dict chain semantics (last matching dict wins).
    let valid = ChatTemplate::from_source(
        concat!(
            "{{ [1, 2] | chain([3, 4]) | tojson }}|",
            "{{ range(2) | chain([2, 3]) | tojson }}|",
            "{{ ({'a': 1, 'b': 2} | chain({'b': 3, 'c': 4})) | dictsort | tojson }}"
        ),
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(
        valid.render(&[], &opts).expect("valid chain"),
        r#"[1, 2, 3, 4]|[0, 1, 2, 3]|[["a", 1], ["b", 3], ["c", 4]]"#
    );
}

#[test]
fn r3_h4_comparison_in_attr_map_select_and_sum_meter_dag_and_bounds() {
    let opts = RenderOptions::default();
    let two_dags = concat!(
        "{% set n1 = namespace(a=[1, 1]) %}{% set n2 = namespace(a=[1, 1]) %}",
        "{% for _ in range(18) %}{% set n1.a = [n1.a, n1.a] %}{% set n2.a = [n2.a, n2.a] %}{% endfor %}"
    );
    for tail in [
        "{{ n1.a is lt n2.a }}",
        "{{ n1.a is le n2.a }}",
        "{{ n1.a is gt n2.a }}",
        "{{ n1.a is ge n2.a }}",
        "{{ [n1.a] | select('<', n2.a) | length }}",
        "{{ n1.a is in 'abc' }}",
        "{{ n1.a is in [n2.a] }}",
        "{{ {'k': 1} | attr(n1.a) }}",
        "{{ [{'k': 1}] | map(attribute=n1.a) | length }}",
        "{{ [1] | select(n1.a) | length }}",
        "{{ [{'a': 1}] | selectattr(n1.a) | length }}",
    ] {
        let tpl = ChatTemplate::from_source(&format!("{two_dags}{tail}"), false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("18-doubling DAG must hit fuel in {tail}"));
        match err {
            Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got for {tail}: {msg}"),
            other => panic!("expected Error::Template for {tail}, got: {other:?}"),
        }
    }

    // String sum(start='') exceeding 32 MiB must fail closed before quadratic concatenation.
    let sum_big = ChatTemplate::from_source(
        "{% set s = 'a' * 40000 %}{{ ([s] * 1000) | sum(start='') | length }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert!(sum_big.render(&[], &opts).is_err(), "40 MB string sum must fail closed");
}

#[test]
fn r3_h5_resolve_dotted_path_enforces_segment_depth_across_filters() {
    let opts = RenderOptions::default();
    let deep_path = "{% set p = ('a.' * 200) ~ 'end' %}";
    for tail in [
        "{{ [{'a': 1}] | join('', attribute=p) }}",
        "{{ [{'a': 1}] | min(attribute=p) }}",
        "{{ [{'a': 1}] | max(attribute=p) }}",
        "{{ [{'a': 1}] | groupby(p) | length }}",
        "{{ [{'a': 1}] | map(attribute=p) | length }}",
        "{{ [{'a': 1}] | selectattr(p) | length }}",
        "{{ [{'a': 1}] | rejectattr(p) | length }}",
        "{{ [{'a': 1}] | sum(attribute=p) }}",
    ] {
        let tpl = ChatTemplate::from_source(&format!("{deep_path}{tail}"), false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("201-segment attribute path must fail in {tail}"));
        match err {
            Error::Template(msg) => {
                assert!(msg.contains("maximum depth"), "expected depth error for {tail}, got: {msg}");
            }
            other => panic!("expected Error::Template for {tail}, got: {other:?}"),
        }
    }
}

#[test]
fn r3_m1_str_format_handles_brace_fill_colon_in_key_and_path_depth() {
    let opts = RenderOptions::default();
    let ok_tpl = ChatTemplate::from_source(
        r#"{{ "{0:}>5}".format("a") }}|{{ "{0:é>5}".format("a") }}|{{ "{0[a:b]}".format({"a:b": "ok"}) }}"#,
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(ok_tpl.render(&[], &opts).expect("brace fill and colon key"), "}}}}a|ééééa|ok");

    let deep_tpl = ChatTemplate::from_source(
        "{% set f = '{0' ~ ('.a' * 200) ~ '}' %}{{ f.format({'a': 1}) }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    let err = deep_tpl.render(&[], &opts).expect_err("200-segment str.format path must fail depth cap");
    match err {
        Error::Template(msg) => assert!(msg.contains("maximum depth"), "expected depth error, got: {msg}"),
        other => panic!("expected Error::Template, got: {other:?}"),
    }
}

#[test]
fn r3_m2_bounded_jvalue_eq_matches_minijinja_tuples_iterables_and_undef_maps() {
    let opts = RenderOptions::default();
    let tpl = ChatTemplate::from_source(
        concat!(
            "{% set pair = {'a': 1} | items | first %}",
            "{{ pair is eq ['a', 1] }}|",
            "{{ pair is eq pair }}|",
            "{{ range(3) is eq [0, 1, 2] }}|",
            "{{ [0, 1, 2] is eq range(3) }}|",
            "{% set d1 = {'a': missing_var} %}{% set d2 = {'a': missing_var} %}{% set d3 = {'b': missing_var} %}",
            "{{ d1 is eq d2 }}|{{ d1 is eq d3 }}"
        ),
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(tpl.render(&[], &opts).expect("bounded eq parity"), "False|True|True|True|True|False");
}

#[test]
fn r3_l1_l2_l3_splitlines_trailing_cap_and_unicode_case_precheck() {
    let opts = RenderOptions::default();

    // L1: 250,000 newlines plus trailing 'x' = 250,001 pieces (> MAX_SPLIT_PIECES = 250,000).
    let l1_tpl = ChatTemplate::from_source(
        "{% set s = ('\\n' * 250000) ~ 'x' %}{{ s.splitlines(true) | length }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert!(l1_tpl.render(&[], &opts).is_err(), "splitlines(true) trailing piece past 250,000 must fail");

    // L2: Non-ASCII uppercase I-dot ('\u{0130}', 2 bytes) expands to 3 bytes on lowercase/title/capitalize.
    let l2_tpl = ChatTemplate::from_source("{{ '\u{0130}\u{0130}' | title }}|{{ '\u{0130}\u{0130}' | capitalize }}", false, Dict::new())
        .expect("compile");
    let l2_out = l2_tpl.render(&[], &opts).expect("unicode title/capitalize");
    assert_eq!(l2_out, "\u{0130}i\u{0307}|\u{0130}i\u{0307}");
}

#[test]
fn r3_adversarial_cycles_chain_zip_strip_and_parity() {
    let opts = RenderOptions::default();

    // 1. H2: Linear O(|s| + |chars|) strip/lstrip/rstrip/trim with 100K chars plus non-ASCII and cyclic trim arg.
    let strip_tpl = ChatTemplate::from_source(
        concat!(
            "{% set s = 'a' * 100000 %}{% set c = ('b' * 100000) ~ 'a' %}",
            "{{ s.strip(c) }}|{{ s.lstrip(c) }}|{{ s.rstrip(c) }}|{{ s | trim(c) }}|",
            "{{ '\u{00e9}\u{00e9}x\u{00e9}'.strip('\u{00e9}') }}|{{ '\u{00e9}\u{00e9}x\u{00e9}' | trim('\u{00e9}') }}"
        ),
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(strip_tpl.render(&[], &opts).expect("linear strip/trim"), "||||x|x");

    // 2. H3: 33-iter empty-list chain (no 206 GB MergeSeq OOM) and 28-iter dict chain (no 2^28 MergeDict hang).
    let empty_chain = ChatTemplate::from_source(
        "{% set ns = namespace(a=[]) %}{% for _ in range(33) %}{% set ns.a = ns.a | chain(ns.a) %}{% endfor %}{{ ns.a | length }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(empty_chain.render(&[], &opts).expect("33-iter empty chain"), "0");

    let dict_chain = ChatTemplate::from_source(
        concat!(
            "{% set ns = namespace(d={'a': 1}) %}",
            "{% for _ in range(28) %}{% set ns.d = ns.d | chain(ns.d) %}{% endfor %}",
            "{{ ns.d.get('missing') }}|{{ ns.d.keys() | first }}|{{ '%(a)s' | format(ns.d) }}"
        ),
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(dict_chain.render(&[], &opts).expect("28-iter dict chain"), "None|a|1");

    let dict_chain_missing = ChatTemplate::from_source(
        "{% set ns = namespace(d={'a': 1}) %}{% for _ in range(28) %}{% set ns.d = ns.d | chain(ns.d) %}{% endfor %}{{ '%(missing)s' | format(ns.d) }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert!(dict_chain_missing.render(&[], &opts).is_err(), "missing key in chained dict must error cleanly");

    // 3. Sweep (zip): 30-iter zip doubling must not build 2^30 lazy iterator tree on `| first`.
    let zip_first_len = ChatTemplate::from_source(
        "{% set ns = namespace(a=[1]) %}{% for _ in range(30) %}{% set ns.a = ns.a | zip(ns.a) %}{% endfor %}{{ ns.a | first | length }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(zip_first_len.render(&[], &opts).expect("30-iter zip first len"), "2");

    let zip_render = ChatTemplate::from_source(
        "{% set ns = namespace(a=[1]) %}{% for _ in range(30) %}{% set ns.a = ns.a | zip(ns.a) %}{% endfor %}{{ ns.a | first }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert!(zip_render.render(&[], &opts).is_err(), "rendering 30-iter zip DAG must hit fuel limit");

    // 4. H4 + H5 + M1: All cyclic Namespace attacks fail closed (depth or fuel) with zero stack overflow.
    let two_cycles = "{% set ns = namespace() %}{% set ns.a = ns %}{% set ns2 = namespace() %}{% set ns2.a = ns2 %}";
    for tail in [
        "{{ ns is lt ns2 }}",
        "{{ ns is le ns2 }}",
        "{{ ns is gt ns2 }}",
        "{{ ns is ge ns2 }}",
        "{{ [ns] | select('<', ns2) | length }}",
        "{{ [ns] | select('<=', ns2) | length }}",
        "{{ [ns] | select('>', ns2) | length }}",
        "{{ [ns] | select('>=', ns2) | length }}",
        "{{ ns is in 'abc' }}",
        "{{ ns is in {'k': 1} }}",
        "{{ ns is in [ns2] }}",
        "{{ {'k': 1} | attr(ns) }}",
        "{{ [{'k': 1}] | map(attribute=ns) | length }}",
        "{{ [1] | select(ns) | length }}",
        "{{ [1] | reject(ns) | length }}",
        "{{ [{'a': 1}] | selectattr(ns) | length }}",
        "{{ [{'a': 1}] | rejectattr(ns) | length }}",
        "{{ [{'a': 1}] | sum(attribute=ns) }}",
        "{{ 'abc' | trim(ns) }}",
        "{{ {'a': 1} | dictsort(by=ns) }}",
        "{{ [{'a': 1}] | sort(attribute=ns) }}",
        "{% set p = ('a.' * 50000) ~ 'end' %}{{ ([ns] * 100000) | join('', attribute=p) }}",
        "{% set p = ('a.' * 50000) ~ 'end' %}{{ ([ns] * 100000) | min(attribute=p) }}",
        "{% set p = ('a.' * 50000) ~ 'end' %}{{ ([ns] * 100000) | max(attribute=p) }}",
        "{% set p = ('a.' * 50000) ~ 'end' %}{{ ([ns] * 100000) | groupby(p) | length }}",
        "{% set p = ('a.' * 50000) ~ 'end' %}{{ ([ns] * 100000) | map(attribute=p) | length }}",
        "{% set p = ('a.' * 50000) ~ 'end' %}{{ ([ns] * 100000) | selectattr(p) | length }}",
        "{% set p = ('a.' * 50000) ~ 'end' %}{{ ([ns] * 100000) | sum(attribute=p) }}",
        "{% set p = ('a.' * 50000) ~ 'end' %}{{ ([ns] * 100000) | sort(attribute=p) | length }}",
        "{% set f = '{0' ~ ('.a' * 5000) ~ '}' %}{{ f.format(ns) }}",
    ] {
        let tpl = ChatTemplate::from_source(&format!("{two_cycles}{tail}"), false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("cyclic/deep attack must fail closed: {tail}"));
        match err {
            Error::Template(msg) => {
                assert!(
                    msg.contains("depth") || msg.to_lowercase().contains("fuel") || msg.contains("not a string"),
                    "unexpected error for {tail}: {msg}"
                );
            }
            other => panic!("expected Error::Template for {tail}, got: {other:?}"),
        }
    }

    // 5. Positive parity for lt/le/gt/ge/in/attr/map/select/reject/selectattr/rejectattr/sum/zip/dict/namespace.
    let parity = ChatTemplate::from_source(
        concat!(
            "{{ 1 is lt 2 }}|{{ 2 is le 2 }}|{{ 3 is gt 2 }}|{{ 2 is ge 2 }}|",
            "{{ 'b' is in 'abc' }}|{{ 'k' is in {'k': 1} }}|{{ 2 is in [1, 2, 3] }}|",
            "{{ {'k': 7} | attr('k') }}|",
            "{{ [{'a': {'b': 1}}, {'a': {'b': 2}}] | map(attribute='a.b') | tojson }}|",
            "{{ ['a', 'b'] | map('upper') | tojson }}|",
            "{{ [1, 2, 3, 4] | select('>', 2) | tojson }}|",
            "{{ [{'u': {'n': 1}}, {'u': {'n': 5}}] | selectattr('u.n', '>', 2) | map(attribute='u.n') | tojson }}|",
            "{{ [{'p': 2}, {'p': 3}] | sum(attribute='p') }}|",
            "{{ [[1], [2, 3]] | sum(start=[]) | tojson }}|",
            "{{ [1, 2] | zip(['a', 'b']) | tojson }}|",
            "{{ dict({'x': 1}, y=2) | dictsort | tojson }}"
        ),
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(
        parity.render(&[], &opts).expect("positive parity"),
        r#"True|True|True|True|True|True|True|7|[1, 2]|["A", "B"]|[3, 4]|[5]|5|[1, 2, 3]|[[1, "a"], [2, "b"]]|[["x", 1], ["y", 2]]"#
    );
}

#[test]
fn r4_h1_bounded_get_item_meters_iterable_and_string_indexing() {
    let opts = RenderOptions::default();
    // Burn ~9.78M of 10M fuel, leaving ~220K fuel.
    let burn = "{% for _ in range(1630) %}{% for _ in range(2000) %}{% endfor %}{% endfor %}";
    let check_burn = ChatTemplate::from_source(&format!("{burn}ok"), false, Dict::new()).expect("compile");
    assert_eq!(check_burn.render(&[], &opts).expect("burn alone must succeed"), "ok");

    for tail in [
        "{{ ([1] * 500000) | attr(499999) }}",
        "{% set s = 'é' * 200000 %}{% for _ in range(60) %}{{ s | attr(199999) }}{% endfor %}",
        "{{ [[1] * 500000] | map(attribute=499999) | length }}",
        r#"{{ "{0[499999]}".format([1] * 500000) }}"#,
    ] {
        let tpl = ChatTemplate::from_source(&format!("{burn}{tail}"), false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("unmetered indexing must exhaust fuel: {tail}"));
        match err {
            Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got for {tail}: {msg}"),
            other => panic!("expected Error::Template for {tail}, got: {other:?}"),
        }
    }

    // Full unburned H1 100M-element and huge-string repros must hit OutOfFuel immediately without scanning.
    for src in [
        "{{ ([1] * 100000000) | attr(99999999) }}",
        "{{ ([1] * 100000000) | attr(-1) }}",
        "{{ [[1] * 100000000] | map(attribute=99999999, default='x') | length }}",
        "{{ [[1] * 100000000] | map(attribute='99999999') | length }}",
        r#"{{ "{0[99999999]}".format([1] * 100000000) }}"#,
        "{% set s = 'é' * 500000 %}{% for _ in range(1000) %}{{ s | attr(499999) }}{% endfor %}",
    ] {
        let tpl = ChatTemplate::from_source(src, false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("huge H1 repro must hit fuel: {src}"));
        match err {
            Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got for {src}: {msg}"),
            other => panic!("expected Error::Template for {src}, got: {other:?}"),
        }
    }
}

#[test]
fn r4_h2_lower_upper_iterable_and_sameas_tests_meter_strings() {
    let opts = RenderOptions::default();
    let burn = "{% for _ in range(1630) %}{% for _ in range(2000) %}{% endfor %}{% endfor %}";
    let check_burn = ChatTemplate::from_source(&format!("{burn}ok"), false, Dict::new()).expect("compile");
    assert_eq!(check_burn.render(&[], &opts).expect("burn alone must succeed"), "ok");

    for tail in [
        "{% set s = 'a' * 500000 %}{% for _ in range(40) %}{{ s is lower }}{% endfor %}",
        "{% set s = 'A' * 500000 %}{% for _ in range(40) %}{{ s is upper }}{% endfor %}",
        "{% set s1 = 'a' * 500000 %}{% set s2 = 'a' * 500000 %}{% for _ in range(40) %}{{ s1 is sameas s2 }}{% endfor %}",
    ] {
        let tpl = ChatTemplate::from_source(&format!("{burn}{tail}"), false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("string test must exhaust fuel: {tail}"));
        match err {
            Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got for {tail}: {msg}"),
            other => panic!("expected Error::Template for {tail}, got: {other:?}"),
        }
    }

    // Positive parity for `iterable` test (including O(1) string/none/undefined fast path).
    let iter_tpl = ChatTemplate::from_source(
        "{{ 'abc' is iterable }}|{{ none is iterable }}|{{ missing is iterable }}|{{ 42 is iterable }}|{{ [1] is iterable }}|{% set s = 'é' * 500000 %}{{ s is iterable }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(iter_tpl.render(&[], &opts).expect("iterable parity"), "True|True|True|False|True|True");
}

#[test]
fn r4_m1_bounded_jvalue_eq_handles_unsized_iterables_differing_by_one() {
    let opts = RenderOptions::default();
    let tpl = ChatTemplate::from_source(
        concat!(
            "{% set g1 = [{'k': 'a', 'v': 1}] | groupby('k') %}",
            "{% set g2 = [{'k': 'a', 'v': 1}, {'k': 'a', 'v': 2}] | groupby('k') %}",
            "{{ g1[0].list is eq g2[0].list }}|",
            "{{ g2[0].list is eq g1[0].list }}|",
            "{{ g1[0].list is eq g1[0].list }}"
        ),
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(tpl.render(&[], &opts).expect("unsized iterable eq"), "False|False|True");
}

#[test]
fn r4_m2_resolve_dotted_path_indexes_iterables() {
    let opts = RenderOptions::default();
    let tpl = ChatTemplate::from_source(
        concat!(
            "{{ [{'g': 'a', 'v': 1}, {'g': 'b', 'v': 2}] | groupby('g') | map(attribute='list.0.v') | tojson }}|",
            "{{ [range(3), range(4)] | map(attribute='1') | tojson }}"
        ),
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(tpl.render(&[], &opts).expect("dotted path on iterables"), "[1, 2]|[1, 1]");
}

#[test]
fn r4_m3_sum_strings_does_not_mark_unsafe_items_safe() {
    let opts = RenderOptions::default();
    let tpl = ChatTemplate::from_source(
        r#"{{ (["<script>"] | sum(start="" | safe)) | e }}|{{ (["<b>" | safe] | sum(start="" | safe)) | e }}"#,
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(tpl.render(&[], &opts).expect("sum_strings safety"), "&lt;script&gt;|<b>");
}

#[test]
fn r4_l1_map_lookups_charge_fuel_for_large_string_keys() {
    let opts = RenderOptions::default();
    let burn = "{% for _ in range(1630) %}{% for _ in range(2000) %}{% endfor %}{% endfor %}";
    let check_burn = ChatTemplate::from_source(&format!("{burn}ok"), false, Dict::new()).expect("compile");
    assert_eq!(check_burn.render(&[], &opts).expect("burn alone must succeed"), "ok");

    for tail in [
        "{% set k = 'x' * 500000 %}{% for _ in range(50) %}{{ k is in {'a': 1} }}{% endfor %}",
        "{% set k = 'x' * 500000 %}{% for _ in range(50) %}{{ {'a': 1} | attr(k) }}{% endfor %}",
        "{% set k = 'x' * 500000 %}{% for _ in range(50) %}{{ {'a': 1}.get(k) }}{% endfor %}",
    ] {
        let tpl = ChatTemplate::from_source(&format!("{burn}{tail}"), false, Dict::new()).expect("compile");
        let err = tpl.render(&[], &opts).expect_err(&format!("large string key lookup must exhaust fuel: {tail}"));
        match err {
            Error::Template(msg) => assert!(msg.to_lowercase().contains("fuel"), "got for {tail}: {msg}"),
            other => panic!("expected Error::Template for {tail}, got: {other:?}"),
        }
    }
}

#[test]
fn r4_l2_selectattr_rejects_unknown_test_before_building_pairs() {
    let opts = RenderOptions::default();
    let burn = "{% for _ in range(1650) %}{% for _ in range(2000) %}{% endfor %}{% endfor %}";
    let check_burn = ChatTemplate::from_source(&format!("{burn}ok"), false, Dict::new()).expect("compile");
    assert_eq!(check_burn.render(&[], &opts).expect("burn alone must succeed"), "ok");

    let tpl = ChatTemplate::from_source(
        &format!("{burn}{{{{ ([{{'a': 1}}] * 150000) | selectattr('a', 'no_such_test_xyz') }}}}"),
        false,
        Dict::new(),
    )
    .expect("compile");
    let err = tpl.render(&[], &opts).expect_err("unknown test must fail immediately before building pairs");
    match err {
        Error::Template(msg) => {
            assert!(msg.to_lowercase().contains("unknown test"), "expected unknown test error, got: {msg}");
        }
        other => panic!("expected Error::Template, got: {other:?}"),
    }
}

#[test]
fn namespace_cycles_are_broken_after_render_without_leaking() {
    let opts = RenderOptions::default();
    let mutual = ChatTemplate::from_source(
        concat!(
            "{% set a = namespace() %}",
            "{% set b = namespace({'bad-key': a}) %}",
            "{% set a.x = [b] %}",
            "{{ a is sameas a }}|{{ a is sameas b }}"
        ),
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(mutual.render(&[], &opts).expect("mutual cycle cleanup"), "True|False");

    let normal = ChatTemplate::from_source(
        "{% set ns = namespace(found=false) %}{% set ns.found = true %}{{ ns.found }}",
        false,
        Dict::new(),
    )
    .expect("compile");
    assert_eq!(normal.render(&[], &opts).expect("non-cyclic namespace"), "True");
}
