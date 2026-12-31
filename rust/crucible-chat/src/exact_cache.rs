//! A small cache for a pure function of JSON values. Agent clients send the same tool list with every turn, and the
//! checks and grammars of that list cost more than one comparison with the last ones. A hit compares the whole input,
//! so no hash collision can give the result of another input. The first request with an input leaves only its hash
//! here: a client that sends other tools each time does not pay for copies that no request reads.
use crate::fold_hasher::FoldHasher;
use crate::Value;
use std::collections::VecDeque;
use std::hash::{BuildHasher, Hash, Hasher, RandomState};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

const MAX_ENTRIES: usize = 16;
/// The most bytes of one input with its result, and of all entries.
const MAX_ENTRY_BYTES: usize = 1 << 20;
const MAX_BYTES: usize = 8 << 20;

/// The input: options as text, then lists of values.
struct Entry<V> {
    options: String,
    lists: Vec<Vec<Value>>,
    input_hash: u64,
    bytes: usize,
    result: Arc<V>,
}

/// A client chooses the inputs, so the hash starts at a secret random value: a client cannot prepare inputs that share
/// one hash.
static HASH_SEED: LazyLock<u64> = LazyLock::new(|| RandomState::new().hash_one(0u8));

struct State<V> {
    /// The least recently used entry first.
    entries: VecDeque<Arc<Entry<V>>>,
    /// The hashes of the last inputs that had no entry, the oldest one first.
    seen: VecDeque<u64>,
}

pub struct ExactCache<V> {
    state: Mutex<State<V>>,
}

const MAP_ENTRY_BYTES: usize = size_of::<String>() + 2 * size_of::<usize>();

/// The approximate memory of a copy of the value.
pub fn value_bytes(value: &Value) -> usize {
    size_of::<Value>()
        + match value {
            Value::Null | Value::Bool(_) | Value::Int(_) | Value::Float(_) => 0,
            Value::Big(text) | Value::Str(text) => text.len(),
            Value::List(items) => list_bytes(items),
            Value::Dict(map) => map.iter().map(|(key, item)| MAP_ENTRY_BYTES + key.len() + value_bytes(item)).sum(),
        }
}

pub fn list_bytes(items: &[Value]) -> usize {
    items.iter().map(value_bytes).sum()
}

/// The length goes first: the hasher fills the last word with zeros, so without it "a" and "a\0" have one hash for
/// every seed.
fn hash_text(text: &str, hasher: &mut FoldHasher) {
    hasher.write_usize(text.len());
    hasher.write(text.as_bytes());
}

/// Hash the value, and give its value_bytes: one walk for both.
fn hash_value(value: &Value, hasher: &mut FoldHasher) -> usize {
    std::mem::discriminant(value).hash(hasher);
    size_of::<Value>()
        + match value {
            Value::Null => 0,
            Value::Bool(flag) => {
                flag.hash(hasher);
                0
            }
            Value::Int(number) => {
                number.hash(hasher);
                0
            }
            Value::Float(number) => {
                number.to_bits().hash(hasher);
                0
            }
            Value::Big(text) | Value::Str(text) => {
                hash_text(text, hasher);
                text.len()
            }
            Value::List(items) => hash_list(items, hasher),
            Value::Dict(map) => {
                map.len().hash(hasher);
                let entry = |(key, item): (&String, &Value)| {
                    hash_text(key, hasher);
                    MAP_ENTRY_BYTES + key.len() + hash_value(item, hasher)
                };
                map.iter().map(entry).sum()
            }
        }
}

fn hash_list(items: &[Value], hasher: &mut FoldHasher) -> usize {
    items.len().hash(hasher);
    items.iter().map(|item| hash_value(item, hasher)).sum()
}

/// The hash of an input, and its bytes.
fn hash_input(seed: u64, options: &str, lists: &[&[Value]]) -> (u64, usize) {
    let mut hasher = FoldHasher::with_seed(seed);
    hash_text(options, &mut hasher);
    let bytes = options.len() + lists.iter().map(|list| hash_list(list, &mut hasher)).sum::<usize>();
    (hasher.finish(), bytes)
}

/// True when no code can see a difference: the types, the order of the keys and the bits of a float are equal.
fn identical(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
        (Value::Big(a), Value::Big(b)) | (Value::Str(a), Value::Str(b)) => a == b,
        (Value::List(a), Value::List(b)) => identical_lists(a, b),
        (Value::Dict(a), Value::Dict(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|((a_key, a), (b_key, b))| a_key == b_key && identical(a, b))
        }
        _ => false,
    }
}

fn identical_lists(a: &[Value], b: &[Value]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| identical(a, b))
}

impl<V> Entry<V> {
    fn has_input(&self, options: &str, lists: &[&[Value]]) -> bool {
        self.options == options
            && self.lists.len() == lists.len()
            && self.lists.iter().zip(lists).all(|(a, b)| identical_lists(a, b))
    }
}

impl<V> Default for ExactCache<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> ExactCache<V> {
    pub const fn new() -> Self {
        Self { state: Mutex::new(State { entries: VecDeque::new(), seen: VecDeque::new() }) }
    }

    fn state(&self) -> MutexGuard<'_, State<V>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The result of compute for this input, which must be all that compute reads. An error is not kept. result_bytes
    /// gives the memory of a result.
    pub fn get_or_compute<E>(
        &self,
        options: &str,
        lists: &[&[Value]],
        result_bytes: impl FnOnce(&V) -> usize,
        compute: impl FnOnce() -> Result<V, E>,
    ) -> Result<Arc<V>, E> {
        // The stand-ins of lone surrogates have a meaning only on this thread, in this request.
        if crate::surrogates::active().is_some() {
            return compute().map(Arc::new);
        }
        let (input_hash, input_bytes) = hash_input(*HASH_SEED, options, lists);
        if input_bytes > MAX_ENTRY_BYTES {
            return compute().map(Arc::new);
        }
        if let Some(result) = self.find(options, lists, input_hash) {
            return Ok(result);
        }
        let result = Arc::new(compute()?);
        let bytes = input_bytes.saturating_add(result_bytes(&result));
        if bytes <= MAX_ENTRY_BYTES && self.seen_before(input_hash) {
            self.keep(Entry {
                options: options.to_owned(),
                lists: lists.iter().map(|list| list.to_vec()).collect(),
                input_hash,
                bytes,
                result: Arc::clone(&result),
            });
        }
        Ok(result)
    }

    /// Record an input without an entry. True: an earlier request had it too.
    fn seen_before(&self, input_hash: u64) -> bool {
        let mut state = self.state();
        if state.seen.contains(&input_hash) {
            return true;
        }
        if state.seen.len() >= MAX_ENTRIES {
            state.seen.pop_front();
        }
        state.seen.push_back(input_hash);
        false
    }

    fn find(&self, options: &str, lists: &[&[Value]], input_hash: u64) -> Option<Arc<V>> {
        // Compare outside the lock: a request with other tools does not wait for it.
        let found = self.state().entries.iter().find(|entry| entry.input_hash == input_hash).cloned()?;
        if !found.has_input(options, lists) {
            return None;
        }
        let entries = &mut self.state().entries;
        if let Some(entry) =
            entries.iter().position(|entry| Arc::ptr_eq(entry, &found)).and_then(|at| entries.remove(at))
        {
            entries.push_back(entry);
        }
        Some(Arc::clone(&found.result))
    }

    fn keep(&self, entry: Entry<V>) {
        let entry = Arc::new(entry);
        let mut dropped = Vec::new();
        let mut state = self.state();
        let entries = &mut state.entries;
        // Two requests can compute one result at the same time. Another input with this hash stays without an entry, so
        // the lock is never held for a comparison of inputs.
        if entries.iter().any(|kept| kept.input_hash == entry.input_hash) {
            return;
        }
        let mut bytes = entry.bytes + entries.iter().map(|entry| entry.bytes).sum::<usize>();
        while entries.len() >= MAX_ENTRIES || bytes > MAX_BYTES {
            let Some(oldest) = entries.pop_front() else { break };
            bytes -= oldest.bytes;
            dropped.push(oldest);
        }
        entries.push_back(Arc::clone(&entry));
        // The memory of the old entries goes back after the lock.
        drop(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{pyjson, Dict};
    use proptest::prelude::*;
    use std::cell::Cell;

    fn json(text: &str) -> Value {
        pyjson::loads(text).unwrap()
    }

    /// The result of the lookup, and whether it ran the function.
    fn lookup(cache: &ExactCache<String>, options: &str, value: &Value) -> (String, bool) {
        let ran = Cell::new(false);
        let result = cache.get_or_compute(options, &[std::slice::from_ref(value)], String::len, || {
            ran.set(true);
            Ok::<_, ()>(format!("{options} {value:?}"))
        });
        (result.unwrap().as_ref().clone(), ran.get())
    }

    /// The input has an entry after its second request.
    fn fill(cache: &ExactCache<String>, options: &str, value: &Value) {
        assert!(lookup(cache, options, value).1);
        assert!(lookup(cache, options, value).1);
    }

    fn kept(cache: &ExactCache<String>) -> (usize, usize) {
        let state = cache.state();
        assert!(state.seen.len() <= MAX_ENTRIES);
        (state.entries.len(), state.entries.iter().map(|entry| entry.bytes).sum())
    }

    #[test]
    fn inputs_that_differ_in_any_visible_way_do_not_share_a_result() {
        let values = [
            Value::Null,
            Value::Bool(true),
            Value::Bool(false),
            Value::Int(1),
            Value::Float(1.0),
            Value::Float(0.0),
            Value::Float(-0.0),
            Value::Float(f64::NAN),
            Value::Str("1".into()),
            Value::Big("1".into()),
            json("[]"),
            json("{}"),
            json("[[1]]"),
            json("[1]"),
            json(r#"{"a": 1, "b": 2}"#),
            json(r#"{"b": 2, "a": 1}"#),
            json(r#"{"a": 1, "b": 2.0}"#),
        ];
        for (i, a) in values.iter().enumerate() {
            for (j, b) in values.iter().enumerate() {
                assert_eq!(identical(a, b), i == j, "{a:?} {b:?}");
            }
        }
        let cache = ExactCache::new();
        for value in &values[..8] {
            for options in ["a", "b"] {
                fill(&cache, options, value);
                assert_eq!(lookup(&cache, options, value), (format!("{options} {value:?}"), false));
            }
        }
        let lists: [&[&[Value]]; 3] = [&[&values[..2]], &[&values[..1], &values[1..2]], &[&values[..2], &[]]];
        for lists in lists {
            for expected in [true, true, false] {
                let ran = Cell::new(false);
                let run = || Ok::<_, ()>(ran.replace(true).to_string());
                cache.get_or_compute("a", lists, String::len, run).unwrap();
                assert_eq!(ran.get(), expected);
            }
        }
    }

    #[test]
    fn errors_and_large_inputs_and_surrogate_requests_are_not_kept() {
        let cache = ExactCache::<String>::new();
        assert_eq!(cache.get_or_compute("", &[], String::len, || Err(7)), Err(7));
        for _ in 0..3 {
            let result = cache.get_or_compute("", &[], |_| MAX_ENTRY_BYTES + 1, || Ok::<_, ()>("a".into()));
            assert_eq!(result.unwrap().as_str(), "a");
        }
        let large = Value::Str("x".repeat(MAX_ENTRY_BYTES));
        assert!(lookup(&cache, "", &large).1 && lookup(&cache, "", &large).1);
        let before = crate::surrogates::set(crate::surrogates::candidates().next());
        assert!(lookup(&cache, "", &Value::Null).1 && lookup(&cache, "", &Value::Null).1);
        assert_eq!(kept(&cache), (0, 0));
        crate::surrogates::set(None);
        fill(&cache, "", &Value::Null);
        assert_eq!(kept(&cache).0, 1);
        crate::surrogates::set(crate::surrogates::candidates().next());
        assert!(lookup(&cache, "", &Value::Null).1, "a kept result must not go to a request with surrogates");
        crate::surrogates::set(before);
    }

    #[test]
    fn the_least_recently_used_entry_leaves_first() {
        let cache = ExactCache::new();
        for i in 0..MAX_ENTRIES as i64 {
            fill(&cache, "", &Value::Int(i));
        }
        assert!(!lookup(&cache, "", &Value::Int(0)).1);
        fill(&cache, "", &Value::Int(100));
        assert!(!lookup(&cache, "", &Value::Int(0)).1);
        assert!(lookup(&cache, "", &Value::Int(1)).1);
        assert_eq!(kept(&cache).0, MAX_ENTRIES);
    }

    #[test]
    fn threads_with_one_input_keep_one_entry() {
        let cache = ExactCache::new();
        assert!(cache.get_or_compute("", &[], String::len, || Ok::<_, ()>("done".to_string())).is_ok());
        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let run = || {
                        barrier.wait();
                        Ok::<_, ()>("done".to_string())
                    };
                    assert_eq!(cache.get_or_compute("", &[], String::len, run).unwrap().as_str(), "done");
                });
            }
        });
        assert_eq!(kept(&cache).0, 1);
    }

    #[test]
    fn the_hash_of_an_input_depends_on_a_random_seed() {
        let value = json(r#"{"name": "a", "strict": true}"#);
        let lists: &[&[Value]] = &[std::slice::from_ref(&value)];
        assert_eq!(hash_input(7, "a", lists), hash_input(7, "a", lists));
        assert_ne!(hash_input(7, "a", lists).0, hash_input(8, "a", lists).0);
        let cache = ExactCache::new();
        lookup(&cache, "a", &value);
        let seen: Vec<u64> = cache.state().seen.iter().copied().collect();
        assert_eq!(seen, [hash_input(*HASH_SEED, "a", lists).0]);
        assert_ne!(seen, [hash_input(0, "a", lists).0], "the cache must not use a fixed seed");
    }

    /// A seed does not separate two inputs that give the hasher the same words.
    #[test]
    fn texts_with_zero_bytes_and_moved_boundaries_have_different_hashes() {
        let texts = ["a", "a\0", "a\0\0", "a\0\0\0\0\0\0", "a\0\0\0\0\0\0\0", "a\0\0\0\0\0\0\u{1}", "", "\0"];
        let text = |text: &str| Value::Str(text.into());
        let mut inputs: Vec<Vec<Value>> = texts.iter().map(|t| vec![text(t)]).collect();
        inputs.extend(texts.iter().map(|key| vec![Value::Dict(Dict::from_iter([(key.to_string(), Value::Null)]))]));
        inputs.extend([vec![text("ab"), text("c")], vec![text("a"), text("bc")], vec![text("abc"), text("")]]);
        for seed in [0, 1, *HASH_SEED] {
            let hashes: std::collections::HashSet<u64> =
                inputs.iter().map(|input| hash_input(seed, "", &[input]).0).collect();
            assert_eq!(hashes.len(), inputs.len(), "seed {seed}");
        }
    }

    #[test]
    fn an_input_with_the_hash_of_an_entry_gets_its_own_result_and_no_entry() {
        let cache = ExactCache::new();
        let entry = |options: &str| Entry {
            options: options.to_owned(),
            lists: vec![],
            input_hash: 5,
            bytes: options.len(),
            result: Arc::new(options.to_owned()),
        };
        cache.keep(entry("a"));
        cache.keep(entry("b"));
        assert_eq!(kept(&cache), (1, 1));
        assert_eq!(cache.find("a", &[], 5).as_deref().map(String::as_str), Some("a"));
        assert!(cache.find("b", &[], 5).is_none());
    }

    fn values() -> impl Strategy<Value = Value> {
        let leaf = prop_oneof![
            Just(Value::Null),
            any::<bool>().prop_map(Value::Bool),
            (0i64..3).prop_map(Value::Int),
            (0i64..3).prop_map(|i| Value::Float(i as f64)),
            "[ab]{0,2}".prop_map(Value::Str),
        ];
        leaf.prop_recursive(3, 12, 3, |inner| {
            prop_oneof![
                prop::collection::vec(inner.clone(), 0..3).prop_map(Value::List),
                prop::collection::vec(("[ab]", inner), 0..3).prop_map(|items| Value::Dict(Dict::from_iter(items))),
            ]
        })
    }

    proptest! {
        #[test]
        fn one_walk_gives_the_hash_and_the_bytes(value in values()) {
            let mut hashers = [FoldHasher::default(), FoldHasher::default()];
            prop_assert_eq!(hash_value(&value, &mut hashers[0]), value_bytes(&value));
            hash_value(&value.clone(), &mut hashers[1]);
            prop_assert_eq!(hashers[0].finish(), hashers[1].finish());
        }

        #[test]
        fn a_run_of_lookups_gives_the_results_of_the_function(
            inputs in prop::collection::vec((values(), 0usize..4), 1..60),
        ) {
            let cache = ExactCache::new();
            for (value, pad) in &inputs {
                // Long options make the byte limit apply, not only the entry limit.
                let options = "o".repeat(pad * MAX_ENTRY_BYTES / 7);
                prop_assert_eq!(lookup(&cache, &options, value).0, format!("{options} {value:?}"));
                let (entries, bytes) = kept(&cache);
                prop_assert!(entries <= MAX_ENTRIES && bytes <= MAX_BYTES);
            }
        }
    }
}
