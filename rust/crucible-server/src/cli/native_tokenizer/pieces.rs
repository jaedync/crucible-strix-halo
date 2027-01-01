//! Cache only complete, independently tokenized pieces. A byte prefix inside a piece can change
//! its last BPE merge when a turn appends text. The tokenizer and its vocabulary are immutable
//! for the lifetime of this cache.
//!
//! The reuse of the pieces of a completion prompt has the same pattern as the tokenizer cache in the router of
//! sgl-project/sglang (Apache-2.0, https://github.com/sgl-project/sglang/pull/11688).
use super::{has_surrogate, Kind, NativeTokenizer};
use crate::cli::startup::{Call, A};
use crate::request::Request;
use crucible_chat::content::Restore;
use crucible_chat::exact_cache::SecretTextState;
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

/// About eight prompts of 250K tokens.
const COMPLETION_LIMITS: Limits = Limits { bytes: 16 * 1024 * 1024, entries: 4096 };

#[derive(Default)]
pub(crate) struct PieceCache {
    state: Mutex<State>,
    limits: Limits,
}

/// The completions have a cache of their own: a client that sends many different documents must not remove the pieces of
/// the live chats.
pub(super) struct PieceCaches {
    pub(super) chats: PieceCache,
    completions: PieceCache,
}

#[derive(Default)]
struct State {
    /// The IDs of a text without and with special tokens. Two chats can need one text in both modes.
    ids: [HashMap<Arc<str>, Arc<[u32]>, SecretTextState>; 2],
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

pub(super) fn nemo_text_bytes(segments: &[nemochonk::Segment]) -> usize {
    segments
        .iter()
        .map(|segment| match segment {
            nemochonk::Segment::Text(text) => text.len(),
            nemochonk::Segment::Control(_) => 0,
        })
        .sum()
}

impl NativeTokenizer {
    /// The input budget applies to all tokenizers in the server, including auxiliary encodings.
    pub(super) fn admit_encoding(&self, bytes: usize) -> crate::error::Res<crate::service::BytePermit<'static>> {
        crate::service::check_prompt_bytes(bytes)?;
        Ok(self.input.reserve(bytes as u64)?)
    }

    pub(super) fn enable_piece_cache(&mut self) {
        let deterministic = self.is_deterministic_tokenizer();
        // A content encoder splits the rendered text at the control tokens and encodes each piece on its own.
        let split = matches!(&self.kind, Kind::Hf { content: Some(_), .. } | Kind::NemoChonk { .. });
        if deterministic && (self.qwen4 || self.deepseekv41 || split) {
            let completions = PieceCache { limits: COMPLETION_LIMITS, ..PieceCache::default() };
            self.pieces = Some(PieceCaches { chats: PieceCache::default(), completions });
        }
    }

    pub(super) fn piece_caches(&self, request: &Request) -> Option<&PieceCaches> {
        self.pieces.as_ref().filter(|_| request.cache_control == "auto" && request.images.is_empty())
    }

    /// The IDs of a completion prompt. A client that sends one long prompt again, or with more text after it, gets the
    /// pieces that the cache holds.
    pub(super) fn encode_completion(&self, request: &Request, text: &str) -> Result<Vec<i64>, String> {
        let no_restore = Restore::new();
        let Some(PieceCaches { completions: cache, .. }) = self.piece_caches(request) else {
            return self.encode_prompt_text(text, &no_restore);
        };
        // The stand-ins of surrogates belong to this thread: check them before another thread gets the text.
        if has_surrogate(text) {
            return Err("lone surrogate in prompt".into());
        }
        let ids = match &self.kind {
            Kind::NemoChonk { tokenizer, .. } => {
                let pieces: Vec<_> = nano_pieces(text).map(|piece| (piece, false)).collect();
                cache.encode_all(&pieces, |missing| {
                    let encode = |worker: usize, (text, _): &(&str, bool)| tokenizer.encode_on(worker, text);
                    crucible_chat::parallel::map_ordered(missing, |(text, _)| text.len(), encode)
                })
            }
            // The Qwen4 split pattern also ends a match at each boundary of nano_pieces, which is after a line feed. A
            // control token with a line feed can cross such a boundary.
            Kind::Qwen4 { segment, .. } if segment.is_tiktoken() && !segment.has_control_with('\n') => {
                let pieces: Vec<_> = nano_pieces(text).map(|piece| (piece, true)).collect();
                cache.encode_all(&pieces, |missing| segment.tokenize_segments(missing))
            }
            Kind::Qwen4 { segment, .. } => {
                cache.encode_all(&[(text, true)], |missing| segment.tokenize_segments(missing))
            }
            Kind::DeepseekV41 { tokenizer } => {
                cache.encode_all(&[(text, true)], |missing| tokenizer.tokenize_segments(missing))
            }
            Kind::Hf { .. } => return self.encode_pieces(text, &no_restore, Some(cache)),
        };
        ids.map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
            let segs = [nemochonk::Segment::Text(format!("{prefix}{tail}{prefix}{tail}").into())];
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
        for end in [" ", "\0", "\0\0"] {
            assert!(cache.get(&(text.clone() + end), false).is_none());
        }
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

    /// A Qwen4 vocabulary file with the bytes and the merges of a few words.
    fn tiktoken_vocab() -> String {
        use base64::Engine as _;
        let words = ["ab", "abc", " a", "\n\n", "  ", "'s", "//", "/\n", "\n/", "12", "\n ", " \n"];
        let tokens = (0..=255u8).map(|b| vec![b]).chain(words.iter().map(|word| word.as_bytes().to_vec()));
        let base64 = base64::engine::general_purpose::STANDARD;
        let line = |(rank, token): (usize, Vec<u8>)| format!("{} {rank}\n", base64.encode(token));
        tokens.enumerate().map(line).collect()
    }

    #[test]
    fn a_completion_gets_the_ids_of_the_encoder_from_the_cache_too() {
        use super::super::tests::{flash_added, make_temp_ckpt, synthetic_hf_tokenizer_json};
        let config = r#"{"model_type":"qwen4_moe","hidden_size":2048}"#;
        for (tiktoken, control) in [(true, None), (true, Some("<a\nb>")), (false, None)] {
            let name = format!("completion-{tiktoken}-{}", control.is_some());
            let dir = make_temp_ckpt(&name, config, &synthetic_hf_tokenizer_json(&flash_added()));
            if tiktoken {
                std::fs::write(dir.join("tiktoken.model"), tiktoken_vocab()).unwrap();
            }
            if let Some(control) = control {
                let config = format!("{{\"added_tokens_decoder\": {{\"151700\": {{\"content\": {control:?}}}}}}}");
                std::fs::write(dir.join("tokenizer_config.json"), config).unwrap();
            }
            let mut tok = NativeTokenizer::load(&dir, "text").unwrap();
            std::fs::remove_dir_all(&dir).unwrap();
            assert!(matches!(&tok.kind, Kind::Qwen4 { segment, .. } if segment.is_tiktoken() == tiktoken));
            tok.enable_piece_cache();
            let mut request = Request::new("completion", "m", 1, 0);
            let mut text = String::new();
            let words = [control.unwrap_or("ab"), "abc's a 12\n", "// ab\n/\n", "<|im_end|>\n", "a<|im_start|>ab"];
            let lines = [&words[..], &["\n\n  \n", " \t \n", "\r\n x", "/"]].concat();
            let mut seed = 7usize;
            for turn in 0..12 {
                for _ in 0..1500 {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
                    text.push_str(lines[(seed >> 16) % lines.len()]);
                }
                let expected = tok.encode_prompt_text(&text, &Restore::new()).unwrap();
                for _ in 0..2 {
                    assert_eq!(tok.encode_completion(&request, &text).unwrap(), expected, "turn {turn}");
                }
            }
            let entries = |cache: &PieceCache| cache.state.lock().unwrap().order.len();
            let caches = tok.pieces.as_ref().unwrap();
            let held = entries(&caches.completions);
            assert_eq!(entries(&caches.chats), 0, "the chats keep their own cache");
            assert!(held > 0, "the cache kept no piece");
            request.cache_control = "bypass".into();
            tok.encode_completion(&request, &"b".repeat(4096)).unwrap();
            assert_eq!(entries(&caches.completions), held);

            request.cache_control = "auto".into();
            let before = crucible_chat::surrogates::set(crucible_chat::surrogates::candidates().next());
            let base = crucible_chat::surrogates::active().unwrap();
            let lone = format!("{}{}", crucible_chat::surrogates::stand_in(0xd800, base), "a".repeat(500));
            let refused = tok.encode_completion(&request, &lone);
            crucible_chat::surrogates::set(before);
            assert!(refused.is_err());
        }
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
