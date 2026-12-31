//! Deterministic O(N) allocation and buffer-compaction tests for streaming tool parsers.
//! Uses a GlobalAlloc byte counter instead of wall-clock timing bounds.
use crucible_chat::pyjson;
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_chat::tools::qwen4::Qwen4ToolParser;
use crucible_chat::tools::stream::ToolCallStream;
use crucible_chat::value::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::rc::Rc;

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc(size: usize) {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = THREAD_ALLOC_BYTES.try_with(|bytes| bytes.set(bytes.get().saturating_add(size)));
        }
    });
}

// SAFETY: Every GlobalAlloc method delegates directly to `std::alloc::System` with identical
// arguments and preconditions, and updates only const-initialized thread-local Cell counters.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        // SAFETY: Preconditions match GlobalAlloc::alloc and forward unchanged to System.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` came from this allocator's `System` allocation.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        // SAFETY: Preconditions match GlobalAlloc::alloc_zeroed and forward unchanged to System.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        // SAFETY: Preconditions match GlobalAlloc::realloc and forward unchanged to System.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

struct TrackGuard;

impl Drop for TrackGuard {
    fn drop(&mut self) {
        let _ = TRACKING.try_with(|tracking| tracking.set(false));
    }
}

fn measure_alloc<T>(f: impl FnOnce() -> T) -> (T, usize) {
    THREAD_ALLOC_BYTES.with(|bytes| bytes.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    let _guard = TrackGuard;
    let out = f();
    TRACKING.with(|tracking| tracking.set(false));
    let bytes = THREAD_ALLOC_BYTES.with(Cell::get);
    (out, bytes)
}

fn non_strict_write_tools() -> Vec<Value> {
    pyjson::loads(
        r#"[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"content":{"type":"string"}},"required":["content"]}}}]"#,
    )
    .unwrap()
    .as_list()
    .unwrap()
    .to_vec()
}

fn push_arg_deltas(deltas: &[Value], out: &mut String) {
    for delta in deltas {
        if let Some(items) = delta.get("tool_calls").and_then(Value::as_list) {
            for item in items {
                if let Some(args) = item
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(Value::as_str)
                {
                    out.push_str(args);
                }
            }
        }
    }
}

fn measure_stream_alloc(flavor: Flavor, input: &str, chunk_size: usize, req: &ToolRequest) -> (String, usize) {
    let defs = std::sync::Arc::new(req.definitions().unwrap());
    let req = Rc::new(req.clone());
    measure_alloc(|| {
        let mut stream = ToolCallStream::new(flavor, req, defs, false);
        let mut buf = String::new();
        let mut streamed = String::with_capacity(input.len());
        for bytes in input.as_bytes().chunks(chunk_size) {
            let piece = std::str::from_utf8(bytes).unwrap();
            buf.push_str(piece);
            let deltas = stream.advance(&buf).unwrap();
            push_arg_deltas(&deltas, &mut streamed);
        }
        assert!(!stream.stopped, "{flavor:?} stream must not stop on valid call");
        assert_eq!(stream.calls.len(), 1);
        streamed
    })
}

#[test]
fn tool_call_stream_non_strict_and_qwen4_string_allocate_and_scan_linearly() {
    let tools = non_strict_write_tools();
    let chunk = "0123456789abcdef";
    let body_small = chunk.repeat(1_000);
    let body_large = chunk.repeat(4_000);
    assert_eq!(body_large.len(), 64_000);

    for (flavor, newline) in [(Flavor::Checkpoint, "\n"), (Flavor::Qwen4, "\r\n")] {
        let small = format!(
            "<tool_call>{newline}<function=write>{newline}<parameter=content>{newline}{body_small}{newline}</parameter>{newline}</function>{newline}</tool_call>"
        );
        let input = format!(
            "<tool_call>{newline}<function=write>{newline}<parameter=content>{newline}{body_large}{newline}</parameter>{newline}</function>{newline}</tool_call>"
        );
        let req = ToolRequest {
            tools: tools.clone(),
            tool_choice: Value::str("auto"),
            parallel_tool_calls: true,
            constraint: true,
        };
        let mut batch = ToolOutput::new(flavor, req.clone(), false, false).unwrap();
        let _ = batch.feed(&input).unwrap();
        let (batch_msg, _, batch_reason) = batch.finish("stop").unwrap();
        assert_eq!(batch_reason, "tool_calls");
        let expected_args = batch_msg
            .get("tool_calls")
            .and_then(Value::as_list)
            .unwrap()[0]
            .get("function")
            .unwrap()
            .get("arguments")
            .and_then(Value::as_str)
            .unwrap()
            .to_string();

        // 4,000 16-byte chunks vs 1,000 16-byte chunks must scale linearly (<= 5x, vs ~16x O(N^2)).
        let (_, alloc_small) = measure_stream_alloc(flavor, &small, 16, &req);
        let (streamed_16, alloc_16) = measure_stream_alloc(flavor, &input, 16, &req);
        assert_eq!(streamed_16, expected_args, "{flavor:?} 16-byte streamed deltas must match batch");
        assert!(
            alloc_16 <= 5 * alloc_small,
            "{flavor:?} 4x input scaled allocation quadratically: {alloc_16} vs 5 * {alloc_small}"
        );
        assert!(
            alloc_16 <= 160 * input.len(),
            "{flavor:?} 16-byte chunks allocated {alloc_16} bytes for {} input bytes",
            input.len()
        );

        // 250 256-byte chunks (64 KiB) must stay under 32 * input.len() (< 2 MiB) total heap bytes.
        let (streamed_256, alloc_256) = measure_stream_alloc(flavor, &input, 256, &req);
        assert_eq!(streamed_256, expected_args, "{flavor:?} 256-byte streamed deltas must match batch");
        assert!(
            alloc_256 <= 32 * input.len(),
            "{flavor:?} 256-byte chunks allocated {alloc_256} bytes for {} input bytes (limit {})",
            input.len(),
            32 * input.len()
        );
    }
}

#[test]
fn qwen4_tool_parser_compacts_plain_text_and_completed_calls_linearly() {
    let tools = non_strict_write_tools();

    // Part A: 10,000 plain-text chunks with partial `<tool` prefixes must keep buffer <= 10 B.
    let plain_chunk = "plain text <tool";
    let plain_len = plain_chunk.len() * 10_000;
    let ((normal, max_buf), plain_alloc) = measure_alloc(|| {
        let mut parser = Qwen4ToolParser::new();
        let mut normal = String::new();
        let mut max_buf = 0usize;
        for _ in 0..10_000 {
            let r = parser.parse_streaming_increment(plain_chunk, &tools).unwrap();
            normal.push_str(&r.normal_text);
            assert!(r.calls.is_empty());
            max_buf = max_buf.max(parser.buffered_bytes());
        }
        let tail = parser.finish(&tools).unwrap();
        normal.push_str(&tail.normal_text);
        (normal, max_buf)
    });
    assert_eq!(normal.len(), plain_len);
    assert!(max_buf <= 10, "plain-text buffer must stay <= 10 bytes, got {max_buf}");
    assert!(
        plain_alloc <= 32 * plain_len,
        "plain-text allocated {plain_alloc} bytes for {plain_len} input bytes"
    );

    // Part B: 1,000 completed tool calls + one 64 KiB open parameter in 16-byte chunks.
    let one_call = "<tool_call>\n<function=write>\n<parameter=content>\nabc\n</parameter>\n</function>\n</tool_call>";
    let big_body = "0123456789abcdef".repeat(4_000);
    let big_call = format!(
        "<tool_call>\n<function=write>\n<parameter=content>\n{big_body}\n</parameter>\n</function>\n</tool_call>"
    );
    let total_len = one_call.len() * 1_000 + big_call.len();

    let (call_count, calls_alloc) = measure_alloc(|| {
        let mut parser = Qwen4ToolParser::new();
        let mut count = 0usize;
        for _ in 0..1_000 {
            let r = parser.parse_streaming_increment(one_call, &tools).unwrap();
            count += r.calls.len();
            assert_eq!(
                parser.buffered_bytes(),
                0,
                "completed call must compact buffer to 0 bytes"
            );
        }
        for bytes in big_call.as_bytes().chunks(16) {
            let piece = std::str::from_utf8(bytes).unwrap();
            let r = parser.parse_streaming_increment(piece, &tools).unwrap();
            count += r.calls.len();
        }
        let tail = parser.finish(&tools).unwrap();
        count += tail.calls.len();
        assert_eq!(parser.buffered_bytes(), 0);
        count
    });
    assert_eq!(call_count, 1_001);
    assert!(
        calls_alloc <= 32 * total_len,
        "calls + big open param allocated {calls_alloc} bytes for {total_len} input bytes"
    );
}
