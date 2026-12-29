//! Peak Rust heap of the cache breakpoint scan. This process has its own allocator, which counts the live bytes of
//! each thread.
use crucible_server::anthropic::{extract_cache_breakpoints_with_messages, try_extract_cache_breakpoints_with_messages};
use crucible_server::dict;
use crucible_server::request::CacheBreakpoint;
use crucible_server::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Track;
thread_local! {
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static PEAK: Cell<i64> = const { Cell::new(0) };
}

// SAFETY: the counters use const TLS with no allocation or destructor. System receives each original pointer and
// layout without modification. The default realloc and alloc_zeroed call these two methods.
unsafe impl GlobalAlloc for Track {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.set(LIVE.get() + layout.size() as i64);
        PEAK.set(PEAK.get().max(LIVE.get()));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.set(LIVE.get() - layout.size() as i64);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Track = Track;

/// The result of run and the most bytes that it held at one time.
fn peak<T>(run: impl FnOnce() -> T) -> (T, i64) {
    let start = LIVE.get();
    PEAK.set(start);
    let result = run();
    (result, PEAK.get() - start)
}

#[test]
fn a_breakpoint_scan_copies_no_client_content() {
    const RESULTS: usize = 64;
    const RESULT_BYTES: usize = 64 << 10;
    let id = |i: usize| format!("call_{i}");
    let blocks: Vec<Value> = (0..RESULTS)
        .map(|i| {
            Value::Dict(dict! {
                "type" => "tool_result", "tool_use_id" => id(i), "content" => "x".repeat(RESULT_BYTES)
            })
        })
        .chain([Value::Dict(dict! {
            "type" => "text", "text" => "y".repeat(RESULT_BYTES), "cache_control" => dict! {"type" => "ephemeral"}
        })])
        .collect();
    let body = Value::Dict(dict! {"messages" => vec![Value::Dict(dict! {"role" => "user", "content" => blocks})]});
    let normalized: Vec<Value> = (0..RESULTS)
        .rev()
        .map(|i| Value::Dict(dict! {"role" => "tool", "tool_call_id" => id(i), "content" => "x"}))
        .collect();
    for messages in [&[][..], &normalized] {
        let (marks, bytes) = peak(|| extract_cache_breakpoints_with_messages(&body, messages));
        assert_eq!(marks, [CacheBreakpoint::Message(RESULTS)]);
        assert!(bytes < RESULT_BYTES as i64, "{} messages: {bytes} bytes", messages.len());
        let (marks, bytes) = peak(|| try_extract_cache_breakpoints_with_messages(&body, messages).expect("one mark"));
        assert_eq!(marks.len(), 1);
        assert!(bytes < RESULT_BYTES as i64, "{} messages: {bytes} bytes", messages.len());
    }
}
