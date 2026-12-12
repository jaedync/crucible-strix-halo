//! Cache only complete, independently tokenized pieces. A byte prefix inside a piece can change
//! its last BPE merge when a turn appends text. The tokenizer and its vocabulary are immutable
//! for the lifetime of this cache.
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

// Bound payload and bookkeeping separately. Skip short pieces such as role delimiters.
const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_ENTRIES: usize = 2048;
const MIN_BYTES: usize = 128;

#[derive(Default)]
pub(crate) struct PieceCache(Mutex<State>);

#[derive(Default)]
struct State {
    entries: HashMap<Arc<str>, Entry>,
    order: VecDeque<Arc<str>>,
    bytes: usize,
}

struct Entry {
    special: bool,
    ids: Arc<[u32]>,
}

impl PieceCache {
    pub(crate) fn get(&self, text: &str, special: bool) -> Option<Arc<[u32]>> {
        if !(MIN_BYTES..=MAX_BYTES).contains(&text.len()) {
            return None;
        }
        let state = self.0.lock().ok()?;
        let entry = state.entries.get(text)?;
        (entry.special == special).then(|| Arc::clone(&entry.ids))
    }

    pub(crate) fn insert(&self, text: &str, special: bool, ids: &[u32]) {
        let bytes = text.len().saturating_add(std::mem::size_of_val(ids));
        if text.len() < MIN_BYTES || bytes > MAX_BYTES {
            return;
        }
        // Allocate and tokenize outside the lock. Concurrent misses may compute the same IDs.
        let key: Arc<str> = Arc::from(text);
        let entry = Entry { special, ids: Arc::from(ids) };
        let Ok(mut state) = self.0.lock() else { return };
        if let Some(old) = state.entries.remove(text) {
            state.bytes -= text.len() + std::mem::size_of_val(&*old.ids);
            state.order.retain(|s| s.as_ref() != text);
        }
        while state.bytes + bytes > MAX_BYTES || state.entries.len() >= MAX_ENTRIES {
            let oldest = state.order.pop_front().expect("nonempty piece cache");
            let old = state.entries.remove(&oldest).expect("queued piece");
            state.bytes -= oldest.len() + std::mem::size_of_val(&*old.ids);
        }
        state.bytes += bytes;
        state.order.push_back(Arc::clone(&key));
        state.entries.insert(key, entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_piece_skips_encoding_only_for_identical_mode_and_bytes() {
        let cache = PieceCache::default();
        let text = "<|im_end|>".repeat(100);
        cache.insert(&text, false, &[1, 2]);
        assert_eq!(cache.get(&text, false).as_deref(), Some(&[1, 2][..]));
        assert!(cache.get(&text, true).is_none());
        assert!(cache.get(&(text.clone() + " "), false).is_none());
        cache.insert(&text, true, &[3]);
        assert_eq!(cache.get(&text, true).as_deref(), Some(&[3][..]));
    }

    #[test]
    fn bounded_under_replacement_and_eviction() {
        let cache = PieceCache::default();
        let mut seed = 0xace1_u32;
        for _ in 0..5000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let key = format!("{:0256}", seed % 1500);
            let ids = vec![seed; 1 + (seed % 8192) as usize];
            let mode = seed & 1 != 0;
            cache.insert(&key, mode, &ids);
            assert_eq!(cache.get(&key, mode).as_deref(), Some(ids.as_slice()));
            let state = cache.0.lock().unwrap();
            assert!(state.bytes <= MAX_BYTES && state.entries.len() <= MAX_ENTRIES);
            assert_eq!(state.entries.len(), state.order.len());
            assert_eq!(state.bytes, state.entries.iter().map(|(s, e)| s.len() + e.ids.len() * 4).sum::<usize>());
        }
    }

    #[test]
    fn count_bound_and_fifo_order_survive_overwrite() {
        let cache = PieceCache::default();
        for i in 0..MAX_ENTRIES {
            cache.insert(&format!("{i:0128}"), false, &[1]);
        }
        let first = format!("{:0128}", 0);
        cache.insert(&first, true, &[2]);
        cache.insert(&"p".repeat(128), false, &[3]);
        assert_eq!(cache.get(&first, true).as_deref(), Some(&[2][..]));
        assert!(cache.get(&format!("{:0128}", 1), false).is_none());
        assert_eq!(cache.0.lock().unwrap().entries.len(), MAX_ENTRIES);
    }

    #[test]
    fn concurrent_special_and_plain_reads_never_cross_modes() {
        let cache = PieceCache::default();
        let text = "<|im_end|>".repeat(32);
        std::thread::scope(|scope| {
            for (mode, token) in [(true, 248046), (false, 17)] {
                let cache = &cache;
                let text = &text;
                scope.spawn(move || {
                    for _ in 0..256 {
                        cache.insert(text, mode, &[token]);
                        if let Some(ids) = cache.get(text, mode) {
                            assert_eq!(&*ids, &[token]);
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn oversize_or_tiny_piece_does_not_evict_useful_entries() {
        let cache = PieceCache::default();
        let key = "a".repeat(1024);
        cache.insert(&key, false, &[11]);
        cache.insert("abc", false, &[3]);
        cache.insert(&"x".repeat(MAX_BYTES), false, &[4]);
        assert_eq!(cache.get(&key, false).as_deref(), Some(&[11][..]));
        assert!(cache.get("abc", false).is_none());
        assert_eq!(cache.0.lock().unwrap().entries.len(), 1);
    }
}
