//! Cache only complete, independently tokenized pieces. A byte prefix inside a piece can change
//! its last BPE merge when a turn appends text. The tokenizer and its vocabulary are immutable
//! for the lifetime of this cache.
use crate::cli::startup::{Call, A};
use crucible_chat::{nemochonk, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

/// True when the tokenizer of a server keeps the pieces of its chats: the engine can continue a conversation, from the
/// paged pool or from host snapshots. Else each turn prefills the whole prompt, and its encoding is a small part of that.
pub(in crate::cli) fn reuse_in<O: Clone>(call: &Call<O>) -> bool {
    matches!(call.get("paged_kv_pool"), Some(A::V(Value::Bool(true))))
        || matches!(call.get("conversation_cache_mib"), Some(A::V(Value::Int(n))) if *n > 0)
}

// Skip short pieces such as role delimiters.
const MIN_BYTES: usize = 128;

/// Bound payload and bookkeeping separately.
#[derive(Clone, Copy)]
struct Limits {
    bytes: usize,
    entries: usize,
}

impl Default for Limits {
    /// One 250K-token agent conversation holds about 2 MB and 700 pieces. A turn reads all of them in order, so a cache
    /// that is smaller than the live conversations misses on every piece: leave room for eight long ones.
    fn default() -> Self {
        Limits { bytes: 64 * 1024 * 1024, entries: 16384 }
    }
}

#[derive(Default)]
pub(crate) struct PieceCache {
    state: Mutex<State>,
    limits: Limits,
}

#[derive(Default)]
struct State {
    /// The IDs of a text without and with special tokens. Two chats can need one text in both modes.
    ids: [HashMap<Arc<str>, Arc<[u32]>>; 2],
    /// Each piece and its mode, the oldest one first.
    order: VecDeque<(Arc<str>, bool)>,
    bytes: usize,
}

/// Tekken v15 applies BPE separately to each regex match. A punctuation match can continue
/// through LF and '/', and a whitespace match can cross blank lines. Split only where both
/// must end so breakpoint prefixes can reuse whole pieces of the prompt.
pub(super) fn nano_pieces(mut text: &str) -> impl Iterator<Item = &str> {
    const TARGET: usize = 16 * 1024;
    std::iter::from_fn(move || {
        if text.is_empty() {
            return None;
        }
        // Bound scans on cache hits for both long lines and runs of blank lines.
        let start = text.ceil_char_boundary(TARGET);
        let window = &text[start..text.floor_char_boundary(2 * TARGET)];
        let end = window
            .match_indices('\n')
            .take(32)
            .map(|(i, _)| i + 1)
            .find(|&at| {
                let line = &window[at..];
                !line.starts_with('/') && line.trim_start_matches([' ', '\t']).starts_with(|c: char| !c.is_whitespace())
            })
            .map_or(text.len(), |at| start + at);
        let (piece, rest) = text.split_at(end);
        text = rest;
        Some(piece)
    })
}

impl PieceCache {
    pub(crate) fn get(&self, text: &str, special: bool) -> Option<Arc<[u32]>> {
        if !(MIN_BYTES..=self.limits.bytes).contains(&text.len()) {
            return None;
        }
        self.state.lock().ok()?.ids[usize::from(special)].get(text).cloned()
    }

    pub(crate) fn insert(&self, text: &str, special: bool, ids: &[u32]) {
        let bytes = text.len().saturating_add(std::mem::size_of_val(ids));
        if text.len() < MIN_BYTES || bytes > self.limits.bytes || self.limits.entries == 0 {
            return;
        }
        // Allocate and tokenize outside the lock.
        let (key, ids): (Arc<str>, Arc<[u32]>) = (Arc::from(text), Arc::from(ids));
        let Ok(mut state) = self.state.lock() else { return };
        // Concurrent misses compute the same IDs. The first one stays, at its place in the order.
        if state.ids[usize::from(special)].contains_key(text) {
            return;
        }
        while state.bytes + bytes > self.limits.bytes || state.order.len() >= self.limits.entries {
            let (oldest, mode) = state.order.pop_front().expect("nonempty piece cache");
            let old = state.ids[usize::from(mode)].remove(&oldest).expect("queued piece");
            state.bytes -= oldest.len() + std::mem::size_of_val(&*old);
        }
        state.bytes += bytes;
        state.order.push_back((Arc::clone(&key), special));
        state.ids[usize::from(special)].insert(key, ids);
    }

    /// The IDs of the (text, special) pieces in order. encode gives the IDs of each piece that the cache does not hold.
    pub(super) fn encode_all(
        &self,
        pieces: &[(&str, bool)],
        encode: impl FnOnce(&[(&str, bool)]) -> crucible_chat::Result<Vec<Vec<u32>>>,
    ) -> crucible_chat::Result<Vec<i64>> {
        let hits: Vec<_> = pieces.iter().map(|&(text, special)| self.get(text, special)).collect();
        let missing: Vec<_> = pieces.iter().zip(&hits).filter(|(_, hit)| hit.is_none()).map(|(p, _)| *p).collect();
        let encoded = encode(&missing)?;
        for (&(text, special), ids) in missing.iter().zip(&encoded) {
            self.insert(text, special, ids);
        }
        let mut encoded = encoded.iter();
        Ok(hits
            .iter()
            .flat_map(|hit| hit.as_deref().or_else(|| encoded.next().map(Vec::as_slice)).unwrap_or_default())
            .map(|&id| i64::from(id))
            .collect())
    }

    /// Encode Nano Preview chat segments while caching text pieces >= MIN_BYTES.
    /// Rejects surrogate stand-ins before lookup so thread-local PUA markers cannot hit cached entries.
    pub(crate) fn encode_nemochonk(
        cache: Option<&Self>,
        tokenizer: &nemochonk::Tekken,
        segs: &[nemochonk::Segment],
        has_surrogate: impl Fn(&str) -> bool,
    ) -> crucible_chat::Result<Vec<i64>> {
        // Each control ID, with the count of the pieces before it.
        let mut controls = Vec::new();
        let mut pieces = Vec::new();
        let mut fault = None;
        for seg in segs {
            match seg {
                nemochonk::Segment::Control(id) if nemochonk::is_control(*id) => controls.push((pieces.len(), *id)),
                nemochonk::Segment::Control(_) => {
                    fault = Some(crucible_chat::Error::Tokenizer("unknown prompt control".into()));
                }
                // The stand-ins of surrogates belong to this thread: check them before another thread gets the text.
                nemochonk::Segment::Text(text) if has_surrogate(text) => {
                    fault = Some(crucible_chat::Error::Value("Invalid Unicode in prompt.".into()));
                }
                nemochonk::Segment::Text(text) => pieces.extend(nano_pieces(text)),
            }
            if fault.is_some() {
                break;
            }
        }
        let hits: Vec<_> = pieces.iter().map(|text| cache.and_then(|cache| cache.get(text, false))).collect();
        let missing: Vec<&str> =
            pieces.iter().zip(&hits).filter(|(_, hit)| hit.is_none()).map(|(text, _)| *text).collect();
        let encode = |worker: usize, text: &&str| tokenizer.encode_on(worker, text);
        let encoded = crucible_chat::parallel::map_ordered(&missing, |text| text.len(), encode)?;
        if let Some(fault) = fault {
            return Err(fault);
        }
        for (text, ids) in missing.iter().zip(&encoded).filter(|_| cache.is_some()) {
            cache.into_iter().for_each(|cache| cache.insert(text, false, ids));
        }
        let mut encoded = encoded.iter();
        let mut controls = controls.into_iter().peekable();
        let mut ids = Vec::new();
        for (at, hit) in hits.iter().enumerate() {
            while let Some((_, id)) = controls.next_if(|&(before, _)| before == at) {
                ids.push(i64::from(id));
            }
            let piece = hit.as_deref().or_else(|| encoded.next().map(Vec::as_slice)).unwrap_or_default();
            ids.extend(piece.iter().copied().map(i64::from));
        }
        ids.extend(controls.map(|(_, id)| i64::from(id)));
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_chat::surrogates::has_surrogate;
    use std::path::Path;

    #[test]
    fn nano_pieces_keep_newline_runs_and_numeric_groups_intact() {
        let line = format!("{}\r\n/\n/\n  \n", "雪".repeat(6000));
        let digits = "1234567890".repeat(2000);
        let text = format!("{line}{digits}\n    End");
        let pieces = nano_pieces(&text).collect::<Vec<_>>();
        assert_eq!(pieces, [line.as_str(), &format!("{digits}\n"), "    End"]);
        for tail in ["雪", "   // comment", "\t9", "!", "a"] {
            assert_eq!(nano_pieces(&format!("{line}{tail}")).next(), Some(line.as_str()));
        }
        for tail in ["", "/", "  \t", "\r\n", "\u{0085}\n", "\u{00a0}"] {
            let text = format!("{line}{tail}");
            assert_eq!(nano_pieces(&text).collect::<Vec<_>>(), [text.as_str()]);
        }
        assert_eq!(nano_pieces(&digits).collect::<Vec<_>>(), [digits.as_str()]);
        assert_eq!(nano_pieces("a\nb").collect::<Vec<_>>(), ["a\nb"]);
    }

    #[test]
    fn nano_pieces_fall_back_to_the_whole_segment_without_a_nearby_cut() {
        let no_line = format!("{}\nNext", "a".repeat(40000));
        let blank = format!("{}{}Next", "a".repeat(18000), "\n".repeat(33));
        for text in [&no_line, &blank] {
            assert_eq!(nano_pieces(text).collect::<Vec<_>>(), [text.as_str()]);
        }
    }

    #[test]
    #[ignore = "set NEMOCHONK_CHECKPOINT to a Nano Preview directory with tekken.json"]
    fn nano_cache_shares_complete_lines_and_matches_whole_segment_ids() {
        let root = std::env::var_os("NEMOCHONK_CHECKPOINT").expect("NEMOCHONK_CHECKPOINT");
        let tokenizer = nemochonk::Tekken::load(Path::new(&root)).unwrap();
        let cache = PieceCache::default();
        let prefix = format!("{}1234567.\r\n/\n/\n", "aé 42 ".repeat(3000));
        for tail in ["Chapter two", "9876543210", "雪", "[THINK]", "!", "\t  indented", "  // comment"] {
            let segs = [nemochonk::Segment::Text(format!("{prefix}{tail}{prefix}{tail}"))];
            let cached = PieceCache::encode_nemochonk(Some(&cache), &tokenizer, &segs, has_surrogate).unwrap();
            let whole = tokenizer.encode_chat(&segs).unwrap();
            assert!(cached.iter().copied().eq(whole.into_iter().map(i64::from)));
            assert!(cache.get(&prefix, false).is_some());
        }
    }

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
        assert_eq!(cache.get(&text, false).as_deref(), Some(&[1, 2][..]));
    }

    fn bounded(bytes: usize, entries: usize) -> PieceCache {
        PieceCache { limits: Limits { bytes, entries }, ..Default::default() }
    }

    /// The 1500 texts hold about 46 MB in their two modes. The first cache runs out of bytes, the second one of entries.
    #[test]
    fn bounded_under_replacement_and_eviction() {
        for (cache, full) in [(bounded(16 << 20, 2048), "bytes"), (bounded(64 << 20, 1000), "entries")] {
            let Limits { bytes, entries } = cache.limits;
            let mut seed = 0xace1_u32;
            let (mut evictions, mut repeats, mut most) = (0, 0, (0, 0));
            for _ in 0..5000 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let (piece, mode) = (seed % 1500, seed & (1 << 16) != 0);
                let key = format!("{piece:0256}");
                // A piece has the same IDs each time.
                let ids = vec![piece * 2 + u32::from(mode); 1 + (piece * 5) as usize];
                let known = cache.get(&key, mode).is_some();
                let before = cache.state.lock().unwrap().order.len();
                cache.insert(&key, mode, &ids);
                assert_eq!(cache.get(&key, mode).as_deref(), Some(ids.as_slice()));
                let state = cache.state.lock().unwrap();
                assert!(state.bytes <= bytes && state.order.len() <= entries);
                assert_eq!(state.ids[0].len() + state.ids[1].len(), state.order.len());
                let held = state.ids.iter().flatten().map(|(s, ids)| s.len() + ids.len() * 4).sum::<usize>();
                assert_eq!(state.bytes, held);
                evictions += before + usize::from(!known) - state.order.len();
                repeats += usize::from(known);
                most = (most.0.max(state.bytes), most.1.max(state.order.len()));
            }
            assert!(evictions > 100 && repeats > 100, "{full}: {evictions} evictions, {repeats} repeats");
            // The largest piece has 31 KB, so a cache that evicts for its bytes stays that close to the bound.
            let used = if full == "bytes" { (bytes - most.0) < 64 << 10 } else { most.1 == entries };
            assert!(used, "{full}: {most:?}");
        }
    }

    /// A literal control token in one of two chats gives their common pieces two modes.
    #[test]
    fn chats_in_two_modes_do_not_evict_each_other() {
        let cache = PieceCache::default();
        let mut misses = 0;
        for turn in 0..8 {
            for piece in 0..700 {
                let text = format!("{piece:02000}");
                if cache.get(&text, turn % 2 == 0).is_none() {
                    misses += 1;
                    cache.insert(&text, turn % 2 == 0, &[turn % 2; 250]);
                }
            }
        }
        assert_eq!(misses, 2 * 700);
    }

    #[test]
    fn a_cache_without_room_holds_nothing() {
        for cache in [bounded(16 << 20, 0), bounded(0, 2048)] {
            cache.insert(&"a".repeat(1024), false, &[1]);
            assert!(cache.get(&"a".repeat(1024), false).is_none());
        }
    }

    /// Four turns of eight agents, each with 700 pieces in about 2 MB: only the first turn misses.
    #[test]
    fn the_default_limits_hold_eight_long_conversations() {
        let cache = PieceCache::default();
        let mut misses = 0;
        for _ in 0..4 {
            for piece in 0..8 * 700 {
                let text = format!("{piece:02000}");
                if cache.get(&text, false).is_none() {
                    misses += 1;
                    cache.insert(&text, false, &[7; 250]);
                }
            }
        }
        assert_eq!(misses, 8 * 700);
    }

    #[test]
    fn count_bound_and_fifo_order_survive_overwrite() {
        let cache = bounded(16 << 20, 2048);
        let piece = |i: usize| format!("{i:0128}");
        for i in 0..cache.limits.entries {
            cache.insert(&piece(i), false, &[1]);
        }
        // The same piece again changes nothing. It is still the oldest one.
        cache.insert(&piece(0), false, &[1]);
        assert!(cache.get(&piece(0), false).is_some());
        // Its other mode is a new piece.
        cache.insert(&piece(0), true, &[2]);
        assert!(cache.get(&piece(0), false).is_none());
        assert_eq!(cache.get(&piece(0), true).as_deref(), Some(&[2][..]));
        cache.insert(&"p".repeat(128), false, &[3]);
        assert!(cache.get(&piece(1), false).is_none() && cache.get(&piece(2), false).is_some());
        assert_eq!(cache.state.lock().unwrap().order.len(), cache.limits.entries);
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
                        assert_eq!(cache.get(text, mode).as_deref(), Some(&[token][..]));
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
        cache.insert(&"x".repeat(cache.limits.bytes), false, &[4]);
        assert_eq!(cache.get(&key, false).as_deref(), Some(&[11][..]));
        assert!(cache.get("abc", false).is_none());
        assert_eq!(cache.state.lock().unwrap().order.len(), 1);
    }
}
