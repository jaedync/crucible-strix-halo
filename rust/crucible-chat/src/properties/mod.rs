//! Shared generators for the chat interfaces.
use crate::{pyjson, Value};
use proptest::prelude::*;

mod hy4;
mod json;
mod nano;
mod output;
mod render;
mod schema;
mod xml;

/// Run a check on a thread whose stack is much smaller than that of a server thread. The process aborts when the check
/// takes one stack frame for each level of a deep value.
pub(crate) fn with_small_stack<T: Send>(check: impl FnOnce() -> T + Send) -> T {
    const STACK_BYTES: usize = 64 * 1024;
    std::thread::scope(|scope| {
        std::thread::Builder::new().stack_size(STACK_BYTES).spawn_scoped(scope, check).unwrap().join().unwrap()
    })
}

fn cuts() -> impl Strategy<Value = Vec<usize>> {
    prop::collection::vec(0..1024usize, 1..24)
}

/// Preserve empty chunks at duplicate cuts. Only split between Unicode scalars.
fn partitions<'a>(s: &'a str, cuts: &[usize]) -> [Vec<&'a str>; 3] {
    let offsets: Vec<_> = s.char_indices().map(|(i, _)| i).chain([s.len()]).collect();
    let mut random: Vec<_> = cuts.iter().map(|n| offsets[n % offsets.len()]).collect();
    random.extend([0, s.len()]);
    random.sort_unstable();
    let split = |at: &[usize]| at.windows(2).map(|w| &s[w[0]..w[1]]).collect();
    [vec![s], split(&offsets), split(&random)]
}

/// Call IDs vary per parse. Compare the complete, ordered functions instead.
fn functions(calls: &[Value]) -> Vec<(String, serde_json::Value)> {
    calls
        .iter()
        .map(|call| {
            let f = call.get("function").unwrap();
            let name = f.get("name").unwrap().as_str().unwrap();
            let args = f.get("arguments").unwrap().as_str().unwrap();
            (name.to_owned(), serde_json::from_str(args).unwrap())
        })
        .collect()
}

fn text() -> impl Strategy<Value = String> {
    prop::collection::vec(
        prop_oneof![4 => any::<char>(), 1 => prop::sample::select(vec!['\n', '\u{1c}', '\0', '\\', '"', '雪'])],
        0..12,
    )
    .prop_map(|chars| chars.into_iter().collect())
}

fn value(json: serde_json::Value) -> Value {
    pyjson::loads(&json.to_string()).unwrap()
}
