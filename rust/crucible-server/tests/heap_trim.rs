//! Isolated process integration test for glibc heap reclamation after oversized request rejection.
//!
//! Runs in its own OS process so parallel unit tests cannot race `/proc/self/status` `RssAnon` or `LAST_TRIM_MS`.
//! When `libasan` is preloaded (such as under `bash rust/test_sanitized.sh`), ASan owns `malloc`/`free` and
//! `malloc_trim(0)` does not return ASan quarantine pages to the OS, so the `RssAnon` delta assertion is skipped
//! while the parse/reject/drop/throttle path still runs.
use crucible_server::api::{parse_body, validate_request, ValidateOptions};
use crucible_server::listener::{configure_server_allocator, maybe_trim_heap};

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn rss_anon_kib() -> Option<i64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("RssAnon:") {
            return rest.split_whitespace().next()?.parse().ok();
        }
    }
    None
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn asan_active() -> bool {
    // SAFETY: `dlsym(RTLD_DEFAULT, "__asan_init")` probes only whether libasan is loaded in this process.
    let sym = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"__asan_init".as_ptr()) };
    !sym.is_null()
}

#[test]
fn heap_trim_reclaims_oversized_request_heap_in_isolated_process() {
    configure_server_allocator();
    let mut props = String::with_capacity(16500 * 28);
    for i in 0..16500 {
        if i > 0 {
            props.push(',');
        }
        props.push_str(&format!(r#""f_{i}":{{"type":"string"}}"#));
    }
    let body = format!(
        r#"{{"model":"qwen4","messages":[{{"role":"user","content":"hi"}}],"max_tokens":8,"tools":[{{"type":"function","function":{{"name":"huge_tool","parameters":{{"type":"object","properties":{{{props}}},"required":[]}}}}}}]}}"#
    );
    let opt = ValidateOptions::new("qwen4");
    let parsed = parse_body(body.as_bytes()).expect("valid JSON");
    let err = validate_request(&parsed, "chat", &opt).expect_err("oversized schema must be refused");
    assert_eq!(err.status, 400);
    drop(parsed);

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let before = rss_anon_kib().expect("RssAnon readable");
        assert!(maybe_trim_heap(true), "forced heap trim must execute on Linux glibc");
        let after = rss_anon_kib().expect("RssAnon readable");
        if !asan_active() {
            assert!(
                before - after >= 4 * 1024,
                "expected >= 4 MiB reclaimed after oversized request drop, got before={before} KiB after={after} KiB"
            );
        }
        assert!(!maybe_trim_heap(false), "immediate non-forced trim should be throttled");
    }
}
