//! From rust/: cargo test --release -p crucible-server --test host_perf -- --ignored --nocapture --test-threads=1
//! Use identical CPU affinity for both revisions. No GPU or weights required.
mod e1_common;
#[path = "host_perf/engine.rs"]
mod engine;
#[path = "host_perf/http.rs"]
mod http;
#[path = "host_perf/micro.rs"]
mod micro;

use crucible_server::cli::native_tokenizer::NativeTokenizer;
use crucible_server::sched::lines::LineSink;
use crucible_server::service::Log;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;

struct Count;
thread_local! { static ALLOCS: Cell<u64> = const { Cell::new(0) }; }

// SAFETY: the counters use const TLS with no allocation or destructor. System receives each
// original pointer and layout without modification, including zeroed and resized blocks.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.set(ALLOCS.get() + 1);
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.set(ALLOCS.get() + 1);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCS.set(ALLOCS.get() + 1);
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Count = Count;

struct Quiet;
impl Log for Quiet {
    fn emit(&self, _: &str) {}
    fn stderr(&self, _: &str) {}
}
impl LineSink for Quiet {
    fn emit(&self, _: &str) {}
}

fn tokenizer() -> NativeTokenizer {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("host-perf-{}-{id}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let mut vocab = vec![r#""a":0,"b":1,"Ġ":2,"Ċ":3,"Ã":4,"©":5"#.to_owned()];
    let mut special = vec![];
    for (tag, id) in [
        ("<|endoftext|>", 248044),
        ("<|im_start|>", 248045),
        ("<|im_end|>", 248046),
        ("<tool_call>", 248058),
        ("</tool_call>", 248059),
        ("<think>", 248068),
        ("</think>", 248069),
    ] {
        vocab.push(format!(r#""{tag}":{id}"#));
        special.push(format!(r#"{{"id":{id},"content":"{tag}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#));
    }
    let byte = r#"{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}"#;
    fs::write(dir.join("tokenizer.json"),format!(r#"{{"version":"1.0","added_tokens":[{}],"pre_tokenizer":{byte},"decoder":{byte},"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}}}}"#, special.join(","), vocab.join(","))).unwrap();
    fs::write(dir.join("tokenizer_config.json"),r#"{"eos_token":"<|endoftext|>","chat_template":"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"}"#).unwrap();
    let tokenizer = NativeTokenizer::load(&dir, "text").unwrap();
    fs::remove_dir_all(dir).unwrap();
    tokenizer
}

fn body(pairs: usize, tokens: usize) -> String {
    format!(
        r#"{{"model":"crucible","messages":[{{"role":"system","content":"abab"}},{{"role":"user","content":"{}"}}],"stream":true,"return_token_ids":true,"max_tokens":{tokens},"spec":0}}"#,
        "ab".repeat(pairs)
    )
}
