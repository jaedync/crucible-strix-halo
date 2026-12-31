//! The BPE of the tiktoken library (tiktoken/src/lib.rs, MIT license), for a vocab.tiktoken file: split the text
//! with the pattern, take a piece whole when the vocabulary holds it (Qwen4's ignore_merges), else merge its byte
//! pairs by rank. Special tokens split the text first when they are allowed.
use crate::fold_hasher::FoldHasher;
use crate::parallel::MAX_WORKERS;
use base64::Engine as _;
use fancy_regex::Regex;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::OnceLock;

mod split;
mod vocabulary;

use split::{Splitter, MAX_SCANNED_BYTES};
use vocabulary::Vocabulary;

pub type Rank = u32;

/// The ranks come from the vocabulary file, and a lookup never inserts: no secret seed.
type RankHashes = BuildHasherDefault<FoldHasher>;

/// The buffer of a decoded text starts at this size for each token. Text in a large vocabulary has about this mean.
pub(crate) const MEAN_TOKEN_BYTES: usize = 4;

pub struct Tiktoken {
    encoder: Vocabulary,
    /// The direct scan of a known pattern; None: the regex splits the text.
    splitter: Option<Splitter>,
    decoder: HashMap<Rank, Vec<u8>, RankHashes>,
    specials: HashMap<String, Rank>,
    special_decoder: HashMap<Rank, String, RankHashes>,
    patterns: Patterns,
    /// The patterns of the workers from 1 up (crate::parallel). A regex keeps its match state in a pool, and threads
    /// that share one regex wait for each other at every match.
    worker_patterns: [OnceLock<Patterns>; MAX_WORKERS - 1],
}

#[derive(Clone)]
struct Patterns {
    ordinary: Regex,
    special: Option<Regex>,
}

#[derive(Debug)]
pub struct TiktokenError(pub String);

impl std::fmt::Display for TiktokenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TiktokenError {}

/// tiktoken.load.load_tiktoken_bpe / qwen4_format._load_tiktoken_bpe: "BASE64 RANK" lines.
pub fn load_ranks(text: &str) -> Result<HashMap<Vec<u8>, Rank>, TiktokenError> {
    let mut ranks = HashMap::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(token), Some(rank), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(TiktokenError(format!("bad vocabulary line: {line:?}")));
        };
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(token)
            .map_err(|e| TiktokenError(format!("bad base64 in the vocabulary: {e}")))?;
        let rank: Rank = rank.parse().map_err(|e| TiktokenError(format!("bad rank in the vocabulary: {e}")))?;
        ranks.insert(bytes, rank);
    }
    Ok(ranks)
}

impl Tiktoken {
    pub fn new(
        encoder: HashMap<Vec<u8>, Rank>,
        specials: HashMap<String, Rank>,
        pattern: &str,
    ) -> Result<Self, TiktokenError> {
        if specials.keys().any(|s| s.is_empty()) {
            return Err(TiktokenError("special token string must not be empty".into()));
        }
        let splitter = Splitter::of_pattern(pattern);
        let pattern = Regex::new(pattern).map_err(|e| TiktokenError(format!("bad pattern: {e}")))?;
        let special_pattern = if specials.is_empty() {
            None
        } else {
            let mut names: Vec<&String> = specials.keys().collect();
            // Longest first (with lexicographic tie-breaking) so shorter prefixes never intercept longer control tokens.
            names.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            let joined = names.iter().map(|s| fancy_regex::escape(s).into_owned()).collect::<Vec<_>>().join("|");
            Some(Regex::new(&joined).map_err(|e| TiktokenError(format!("bad special pattern: {e}")))?)
        };
        let decoder = encoder.iter().map(|(k, v)| (*v, k.clone())).collect();
        let special_decoder = specials.iter().map(|(k, v)| (*v, k.clone())).collect();
        let patterns = Patterns { ordinary: pattern, special: special_pattern };
        Ok(Tiktoken {
            encoder: Vocabulary::new(encoder),
            splitter,
            decoder,
            specials,
            special_decoder,
            patterns,
            worker_patterns: Default::default(),
        })
    }

    fn patterns_of(&self, worker: usize) -> &Patterns {
        match worker.checked_sub(1).and_then(|at| self.worker_patterns.get(at)) {
            Some(own) => own.get_or_init(|| self.patterns.clone()),
            None => &self.patterns,
        }
    }

    pub fn special(&self, text: &str) -> Option<Rank> {
        self.specials.get(text).copied()
    }

    pub fn single_token(&self, text: &str) -> Option<Rank> {
        self.encoder.get(text.as_bytes()).or_else(|| self.special(text))
    }

    /// encode(text, allowed_special="all") when allow_special, else encode(text, allowed_special=set(),
    /// disallowed_special=()): every special string is plain text.
    pub fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<Rank>, TiktokenError> {
        self.encode_on(0, text, allow_special)
    }

    /// encode on a worker of crate::parallel::map_ordered.
    pub fn encode_on(&self, worker: usize, text: &str, allow_special: bool) -> Result<Vec<Rank>, TiktokenError> {
        let mut out = Vec::new();
        let mut start = 0;
        loop {
            let next = match (&self.patterns_of(worker).special, allow_special) {
                (Some(re), true) => re.find_from_pos(text, start).map_err(|e| TiktokenError(e.to_string()))?,
                _ => None,
            };
            let end = next.as_ref().map_or(text.len(), |m| m.start());
            self.encode_ordinary(worker, &text[start..end], &mut out, false)?;
            match next {
                Some(m) => {
                    if m.end() <= start || m.end() <= m.start() {
                        return Err(TiktokenError(format!(
                            "special token match made no forward progress at byte offset {start}"
                        )));
                    }
                    let id = *self.specials.get(m.as_str()).ok_or_else(|| {
                        TiktokenError(format!("matched unknown special token {:?}", m.as_str()))
                    })?;
                    out.push(id);
                    start = m.end();
                }
                None => return Ok(out),
            }
        }
    }

    fn encode_piece(&self, piece: &[u8], out: &mut Vec<Rank>, parts: &mut Parts) -> Result<(), TiktokenError> {
        if let Some(token) = self.encoder.get(piece) {
            out.push(token);
            return Ok(());
        }
        byte_pair_encode(piece, &self.encoder, out, parts)
    }

    pub(crate) fn encode_ordinary(
        &self,
        worker: usize,
        text: &str,
        out: &mut Vec<Rank>,
        group_digits: bool,
    ) -> Result<(), TiktokenError> {
        let mut parts = Parts::new();
        let mut encode = |piece: &str| self.encode_match(piece, out, group_digits, &mut parts);
        let regex = &self.patterns_of(worker).ordinary;
        let Some(splitter) = self.splitter else {
            for piece in regex.find_iter(text) {
                encode(piece.map_err(|e| TiktokenError(e.to_string()))?.as_str())?;
            }
            return Ok(());
        };
        let mut start = 0;
        while let Some((mut end, read_to)) = splitter.piece_end(text, start) {
            if read_to - start > MAX_SCANNED_BYTES {
                match regex.find_from_pos(text, start).map_err(|e| TiktokenError(e.to_string()))? {
                    Some(piece) => end = piece.end(),
                    None => return Ok(()),
                }
            }
            encode(&text[start..end])?;
            start = end;
        }
        Ok(())
    }

    /// The tokens of one match of the split pattern.
    fn encode_match(
        &self,
        piece: &str,
        out: &mut Vec<Rank>,
        group_digits: bool,
        parts: &mut Parts,
    ) -> Result<(), TiktokenError> {
        let mut start = 0;
        if group_digits && piece.chars().next().is_some_and(char::is_numeric) {
            // The v15 pattern groups numeric runs in threes from the right. Count Unicode
            // numbers, not bytes. A regex lookahead on every third digit would be quadratic.
            if piece.is_ascii() {
                let first = match piece.len() % 3 {
                    0 => 3,
                    short => short,
                };
                for end in (first..piece.len()).step_by(3) {
                    self.encode_piece(&piece.as_bytes()[start..end], out, parts)?;
                    start = end;
                }
            } else {
                let len = piece.chars().count();
                for (i, (end, _)) in piece.char_indices().enumerate().skip(1) {
                    if (len - i).is_multiple_of(3) {
                        self.encode_piece(&piece.as_bytes()[start..end], out, parts)?;
                        start = end;
                    }
                }
            }
        }
        self.encode_piece(&piece.as_bytes()[start..], out, parts)
    }

    /// The bytes of the tokens (tiktoken decode_bytes).
    pub fn decode_bytes(&self, ids: &[Rank]) -> Result<Vec<u8>, TiktokenError> {
        let mut bytes = Vec::with_capacity(ids.len() * MEAN_TOKEN_BYTES);
        for &id in ids {
            let token = self.token_bytes(id);
            bytes.extend_from_slice(
                token.ok_or_else(|| TiktokenError(format!("Invalid token for decoding: {id}")))?,
            );
        }
        Ok(bytes)
    }

    pub fn token_bytes(&self, id: Rank) -> Option<&[u8]> {
        self.decoder.get(&id).map(Vec::as_slice).or_else(|| self.special_decoder.get(&id).map(String::as_bytes))
    }
}

/// Pieces of at least this many bytes take the heap merge (linear in the piece, up to a log factor); shorter pieces
/// take the scan of the original, which is faster for them. Both give the same parts.
const HEAP_MERGE_BYTES: usize = 128;

/// The parts of a piece: the start of each part, and the rank of the part joined with the next one. The pieces of one
/// text reuse the buffer.
type Parts = Vec<(usize, Rank)>;

/// Set parts to the parts of a piece, then its end: merge the adjacent pair of lowest rank, the leftmost one on a
/// tie, until no pair is in the vocabulary (tiktoken _byte_pair_merge).
fn byte_pair_merge(ranks: &Vocabulary, piece: &[u8], parts: &mut Parts) {
    if piece.len() < HEAP_MERGE_BYTES {
        byte_pair_merge_scan(ranks, piece, parts);
    } else {
        byte_pair_merge_heap(ranks, piece, parts);
    }
}

/// The original merge: after each merge it scans all parts again (quadratic in the piece length).
fn byte_pair_merge_scan(ranks: &Vocabulary, piece: &[u8], parts: &mut Parts) {
    parts.clear();
    let mut min_rank: (Rank, usize) = (Rank::MAX, usize::MAX);
    for i in 0..piece.len() - 1 {
        let rank = ranks.rank(&piece[i..i + 2]);
        if rank < min_rank.0 {
            min_rank = (rank, i);
        }
        parts.push((i, rank));
    }
    parts.push((piece.len() - 1, Rank::MAX));
    parts.push((piece.len(), Rank::MAX));
    let get_rank = |parts: &Parts, i: usize| {
        if (i + 3) < parts.len() {
            ranks.rank(&piece[parts[i].0..parts[i + 3].0])
        } else {
            Rank::MAX
        }
    };
    while min_rank.0 != Rank::MAX {
        let i = min_rank.1;
        if i > 0 {
            parts[i - 1].1 = get_rank(parts, i - 1);
        }
        parts[i].1 = get_rank(parts, i);
        parts.remove(i + 1);
        min_rank = (Rank::MAX, usize::MAX);
        for (i, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
            if rank < min_rank.0 {
                min_rank = (rank, i);
            }
        }
    }
}

/// The same merge with a min-heap of (rank, start) over a linked list of parts, as tiktoken does for long pieces.
/// A part is named by its start byte. A heap entry whose part is gone or whose rank changed is stale and skipped;
/// the (rank, start) order picks the leftmost pair of lowest rank, as the scan does.
fn byte_pair_merge_heap(ranks: &Vocabulary, piece: &[u8], parts: &mut Parts) {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let n = piece.len();
    // next[i] and prev[i] of a live part i; n is the end. rank[i]: the rank of part i joined with the part after it.
    let mut next: Vec<usize> = (1..=n).collect();
    let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
    let mut live = vec![true; n];
    let pair_rank = |next: &Vec<usize>, i: usize| {
        let j = next[i];
        if j >= n {
            Rank::MAX
        } else {
            ranks.rank(&piece[i..next[j].min(n)])
        }
    };
    let mut rank: Vec<Rank> = (0..n).map(|i| pair_rank(&next, i)).collect();
    let mut heap: BinaryHeap<Reverse<(Rank, usize)>> =
        (0..n).filter(|&i| rank[i] != Rank::MAX).map(|i| Reverse((rank[i], i))).collect();
    while let Some(Reverse((r, i))) = heap.pop() {
        if !live[i] || rank[i] != r {
            continue;
        }
        let j = next[i];
        live[j] = false;
        next[i] = next[j];
        if next[j] < n {
            prev[next[j]] = i;
        }
        rank[i] = pair_rank(&next, i);
        if rank[i] != Rank::MAX {
            heap.push(Reverse((rank[i], i)));
        }
        let p = prev[i];
        if p != usize::MAX {
            rank[p] = pair_rank(&next, p);
            if rank[p] != Rank::MAX {
                heap.push(Reverse((rank[p], p)));
            }
        }
    }
    parts.clear();
    let mut i = 0;
    while i < n {
        parts.push((i, Rank::MAX));
        i = next[i];
    }
    parts.push((n, Rank::MAX));
}

fn byte_pair_encode(
    piece: &[u8],
    ranks: &Vocabulary,
    out: &mut Vec<Rank>,
    parts: &mut Parts,
) -> Result<(), TiktokenError> {
    let missing = || TiktokenError("a byte sequence is not in the vocabulary (an incomplete vocabulary file)".into());
    if piece.len() == 1 {
        out.push(ranks.get(piece).ok_or_else(missing)?);
        return Ok(());
    }
    byte_pair_merge(ranks, piece, parts);
    for part in parts.windows(2) {
        out.push(ranks.get(&piece[part[0].0..part[1].0]).ok_or_else(missing)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Every byte, plus merges of "a" runs and of a few mixed pairs (ranks give the merge order).
    fn vocab() -> HashMap<Vec<u8>, Rank> {
        let mut ranks: HashMap<Vec<u8>, Rank> = (0..=255u8).map(|b| (vec![b], Rank::from(b))).collect();
        let mut next: Rank = 256;
        let mut add = |bytes: &[u8], ranks: &mut HashMap<Vec<u8>, Rank>| {
            if !ranks.contains_key(bytes) {
                ranks.insert(bytes.to_vec(), next);
                next += 1;
            }
        };
        for extra in [&b"ab"[..], b"ba", b"bc", b"abc", b"ca", b"cab", b"abab", b"bcbc", b"aab"] {
            add(extra, &mut ranks);
        }
        for len in 2..=64 {
            add(&vec![b'a'; len], &mut ranks);
        }
        ranks
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 2000, ..ProptestConfig::default() })]

        #[test]
        fn heap_merge_gives_the_parts_of_the_scan(piece in prop::collection::vec(prop::sample::select(&b"aabc"[..]), 2..300)) {
            let ranks = Vocabulary::new(vocab());
            prop_assert_eq!(bounds(byte_pair_merge_heap, &ranks, &piece), bounds(byte_pair_merge_scan, &ranks, &piece));
        }

        #[test]
        fn encode_gives_the_tokens_of_the_regex_path(
            parts in prop::collection::vec(prop::sample::select(&[
                "a", "aab", "abcab", "bcbc", "x", "A", "é", "中", "\u{301}", "1", "2345", "٣", " ", "  ", "\n", "\t", "'s", "'",
                "!", "/", "<|s|>", "<|s|>x",
            ][..]), 0..40),
            special in any::<bool>(),
            group_digits in any::<bool>(),
        ) {
            let text = parts.concat();
            for tok in tokenizers_with_a_scan() {
                let by_regex = without_the_scan(tok);
                prop_assert_eq!(tok.encode(&text, special).unwrap(), by_regex.encode(&text, special).unwrap());
                let mut out = [vec![7], vec![7]];
                tok.encode_ordinary(0, &text, &mut out[0], group_digits).unwrap();
                by_regex.encode_ordinary(0, &text, &mut out[1], group_digits).unwrap();
                prop_assert_eq!(&out[0], &out[1]);
            }
        }
    }

    proptest! {
        #[test]
        fn numeric_runs_split_in_threes_from_the_right(
            run in prop_oneof!["[0-9]{1,40}", "[0-9٣４½]{1,20}", "[0-9]{1,9}é?[a-z]{0,4}"],
        ) {
            let tok = &tokenizers_with_a_scan()[1];
            let chars: Vec<char> = run.chars().collect();
            let (mut expected, mut out) = (Vec::new(), Vec::new());
            for group in chars.rchunks(3).rev().map(|group| group.iter().collect::<String>()) {
                tok.encode_piece(group.as_bytes(), &mut expected, &mut Parts::new()).unwrap();
            }
            tok.encode_match(&run, &mut out, chars[0].is_numeric(), &mut Parts::new()).unwrap();
            prop_assert_eq!(out, expected);
        }
    }

    #[test]
    fn decode_reads_the_vocabulary_before_the_special_tokens() {
        let specials = HashMap::from([("<|s|>".to_owned(), 9_000), ("<|b|>".to_owned(), Rank::from(b'b'))]);
        let tok = Tiktoken::new(vocab(), specials, r".").unwrap();
        let ids: Vec<Rank> = b"ab".iter().map(|&b| Rank::from(b)).chain([9_000, tok.single_token("abc").unwrap()]).collect();
        assert_eq!(tok.decode_bytes(&ids).unwrap(), b"ab<|s|>abc");
        assert_eq!(tok.decode_bytes(&[]).unwrap(), b"");
        assert_eq!(tok.decode_bytes(&[97, 8_999]).unwrap_err().0, "Invalid token for decoding: 8999");
        assert_eq!((tok.token_bytes(9_000), tok.token_bytes(8_999)), (Some(&b"<|s|>"[..]), None));
    }

    fn bounds(merge: fn(&Vocabulary, &[u8], &mut Parts), ranks: &Vocabulary, piece: &[u8]) -> Vec<usize> {
        // The buffer of an earlier piece must not change the parts.
        let mut parts = vec![(usize::MAX, 0); 5];
        merge(ranks, piece, &mut parts);
        parts.into_iter().map(|(start, _)| start).collect()
    }

    fn tokenizers_with_a_scan() -> &'static [Tiktoken; 2] {
        static TOKENIZERS: OnceLock<[Tiktoken; 2]> = OnceLock::new();
        TOKENIZERS.get_or_init(|| {
            [crate::tokenizer::QWEN4_PAT_STR, split::TEKKEN_PATTERN].map(|pattern| {
                let tok = Tiktoken::new(vocab(), HashMap::from([("<|s|>".to_owned(), 9_000)]), pattern).unwrap();
                assert!(tok.splitter.is_some());
                tok
            })
        })
    }

    fn without_the_scan(tok: &Tiktoken) -> Tiktoken {
        Tiktoken {
            encoder: Vocabulary::new(vocab()),
            splitter: None,
            decoder: HashMap::default(),
            specials: tok.specials.clone(),
            special_decoder: HashMap::default(),
            patterns: tok.patterns.clone(),
            worker_patterns: Default::default(),
        }
    }

    #[test]
    fn long_runs_give_the_result_or_the_error_of_the_regex() {
        for tok in tokenizers_with_a_scan() {
            let by_regex = without_the_scan(tok);
            for unit in ["a", " ", "\n", "!", "1", "中"] {
                for units in [MAX_SCANNED_BYTES - 1, MAX_SCANNED_BYTES + 2, 1_100_000] {
                    let text = format!("x{}x", unit.repeat(units));
                    let encoded = tok.encode(&text, false).map_err(|e| e.0);
                    assert!(encoded == by_regex.encode(&text, false).map_err(|e| e.0), "{units} of {unit:?}");
                }
            }
            // A piece that ends at the start of a long run: the regex reads the whole run for it. The first case is an
            // error only when the piece and the run are counted together.
            let long = 1_100_000;
            for (start, run, units) in [("\n", " ", 999_983), ("\n", " ", long), ("中", "A", long), ("\u{301}", "A", long)] {
                let text = format!("{}{}x", start.repeat(17), run.repeat(units));
                let encoded = tok.encode(&text, false).map_err(|e| e.0);
                assert!(encoded == by_regex.encode(&text, false).map_err(|e| e.0), "{units} of {run:?} after {start:?}");
            }
        }
    }

    // Review M1 H1: one long piece (a run of letters is one piece of the Qwen pattern) was quadratic; 1 MiB of text
    // took minutes. This size finishes at once with the heap merge and does not finish in a test run without it.
    #[test]
    fn a_long_piece_merges_in_linear_time() {
        let ranks = Vocabulary::new(vocab());
        let piece = vec![b'a'; 1 << 20];
        let bounds = bounds(byte_pair_merge, &ranks, &piece);
        assert_eq!((bounds[0], bounds[bounds.len() - 1]), (0, piece.len()));
        assert!(bounds.windows(2).all(|w| w[0] < w[1] && ranks.get(&piece[w[0]..w[1]]).is_some()));
        assert!(bounds.len() < piece.len() / 32, "{} parts: the merge stopped early", bounds.len());
    }

    #[test]
    fn encode_progress_guard_errors_on_zero_width_special_match() {
        let mut specials = HashMap::new();
        specials.insert(String::new(), 999);
        let tok = Tiktoken {
            encoder: Vocabulary::new(vocab()),
            splitter: None,
            decoder: HashMap::default(),
            specials,
            special_decoder: HashMap::default(),
            patterns: Patterns { ordinary: Regex::new(r".").unwrap(), special: Some(Regex::new("").unwrap()) },
            worker_patterns: Default::default(),
        };
        let err = tok.encode("abc", true).expect_err("zero-width match must fail instead of looping");
        assert!(err.0.contains("forward progress"), "{err}");
    }
}
