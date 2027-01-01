//! server/content_tokens.py ContentEncoder (RA-8): client content with special-token strings is encoded as plain
//! text. Each such string in client content becomes a private-use sentinel before the template renders; the
//! rendered text is split at the special-token strings that remain (the template wrote them, so they keep their
//! IDs), and each piece between them gets the original strings back and is encoded with no added-token matching.
//! A template can also write client content next to other content or next to its own text. A client string that ends
//! with the start of a special-token string, or starts with the end of one, therefore gets a sentinel for the
//! character at that edge. This goes further than the original, which escapes whole strings only. The template sees
//! the sentinel in place of the character, so a replace filter does not change it and a sorted key comes last.
//! Offsets here are byte offsets (the original uses character offsets); they stay inside this module.
use crate::pystr;
use crate::tokenizer::HfPair;
use crate::value::{Dict, Value};
use crate::{Error, Result};
use indexmap::IndexMap;
use regex::Regex;
use sha2::{Digest, Sha256};
use std::borrow::{Borrow, Cow};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

/// Returned texts with generated added tokens that the encoder remembers (a hash and offsets each, no text).
pub const GENERATED_LIMIT: usize = 4096;
/// More copies of one returned text in the output than this make its alignment ambiguous.
pub const MAX_COPIES: usize = 8;
pub const REPLAY_FIELDS: [&str; 2] = ["content", "reasoning_content"];
const SENTINEL_FIRST: u32 = 0x10_0000;
const SENTINEL_LAST: u32 = 0x10_FFFD;

/// {(offset, special-token string)} of the generated added tokens of a returned text (a frozenset in Python).
pub type Kept = BTreeSet<(usize, String)>;
/// {sentinel: special-token string or edge character}: the table that gives a rendered text its strings back.
pub type Restore = BTreeMap<char, String>;
/// escape's result: the messages and the tools with sentinels, and the restore table.
pub type Escaped = (Vec<Value>, Vec<Value>, Restore);

/// One immutable tokenizer's complete pieces. Plain text and template tokens use separate modes.
pub trait EncodingCache {
    fn lookup(&self, text: &str, special: bool) -> Option<Arc<[u32]>>;
    fn remember(&self, text: &str, special: bool, ids: &[u32]);
}

pub struct ContentEncoder {
    /// GENERATED_LIMIT and MAX_COPIES of this encoder (module constants in the original).
    pub generated_limit: usize,
    pub max_copies: usize,
    pair: HfPair,
    ids: IndexMap<String, u32>,
    names: HashMap<u32, String>,
    pattern: Option<Regex>,
    edges: Edges,
    stop_ids: HashSet<u32>,
    generated: Mutex<IndexMap<[u8; 32], (usize, Kept)>>,
}

/// The ways to cut a special-token string in two: the heads end a text, and the tails start one.
#[derive(Default)]
struct Edges {
    heads: HashSet<String>,
    tails: HashSet<String>,
    /// The first characters of the heads and the last characters of the tails: a cheap test before a set lookup.
    head_starts: BTreeSet<char>,
    tail_ends: BTreeSet<char>,
    /// The characters of the longest head or tail.
    width: usize,
}

impl Edges {
    fn new<'a>(names: impl Iterator<Item = &'a String>) -> Edges {
        let mut edges = Edges::default();
        for name in names {
            for (cut, _) in name.char_indices().skip(1) {
                let (head, tail) = name.split_at(cut);
                edges.head_starts.extend(head.chars().next());
                edges.tail_ends.extend(tail.chars().next_back());
                edges.heads.insert(head.to_string());
                edges.tails.insert(tail.to_string());
            }
            edges.width = edges.width.max(name.chars().count().saturating_sub(1));
        }
        edges
    }

    fn starts_with_tail(&self, text: &str) -> bool {
        text.char_indices()
            .take(self.width)
            .any(|(at, c)| self.tail_ends.contains(&c) && self.tails.contains(&text[..at + c.len_utf8()]))
    }

    fn ends_with_head(&self, text: &str) -> bool {
        text.char_indices()
            .rev()
            .take(self.width)
            .any(|(at, c)| self.head_starts.contains(&c) && self.heads.contains(&text[at..]))
    }

    /// The byte ranges of the characters that a special-token string across the start or the end of text must use.
    /// A template can trim the text first, so the trimmed text counts too.
    fn of(&self, text: &str) -> BTreeSet<(usize, usize)> {
        let mut found = BTreeSet::new();
        for part in [text, pystr::lstrip(text)] {
            if let Some(first) = part.chars().next().filter(|_| self.starts_with_tail(part)) {
                let at = text.len() - part.len();
                found.insert((at, at + first.len_utf8()));
            }
        }
        for part in [text, pystr::rstrip(text)] {
            if let Some(last) = part.chars().next_back().filter(|_| self.ends_with_head(part)) {
                found.insert((part.len() - last.len_utf8(), part.len()));
            }
        }
        found
    }
}

fn is_high(c: char) -> bool {
    (c as u32) >= SENTINEL_FIRST
}

const SENTINEL_BYTES: usize = 4;

fn replacements<'a>(text: &'a str, restore: &'a Restore) -> impl Iterator<Item = (usize, &'a str)> {
    // UTF-8 writes U+100000 and above with the first byte 0xF4, which starts no other character.
    text.bytes().enumerate().filter_map(move |(at, byte)| {
        if byte != 0xf4 {
            return None;
        }
        let original = restore.get(&text[at..].chars().next()?)?;
        Some((at, original.as_str()))
    })
}

/// Charge the restored strings before allocating them. A sentinel can also represent one short edge character.
pub fn restored_len(text: &str, restore: &Restore) -> usize {
    if restore.is_empty() {
        return text.len();
    }
    replacements(text, restore)
        .fold(text.len(), |len, (_, original)| (len - SENTINEL_BYTES).saturating_add(original.len()))
}

/// The text with its sentinels replaced by their strings, or None for a text with no sentinel of the table.
pub fn restore_text(text: &str, restore: &Restore) -> Option<String> {
    if restore.is_empty() {
        return None;
    }
    let mut out = String::new();
    let mut pos = 0;
    for (at, original) in replacements(text, restore) {
        out.push_str(&text[pos..at]);
        out.push_str(original);
        pos = at + SENTINEL_BYTES;
    }
    (pos != 0).then(|| out + &text[pos..])
}

impl ContentEncoder {
    /// tokenizer_json: the checkpoint's tokenizer.json text. stop_ids: the family's end-of-turn IDs.
    pub fn new(tokenizer_json: &str, stop_ids: &[u32]) -> Result<ContentEncoder> {
        Self::from_pair(HfPair::from_json(tokenizer_json)?, stop_ids)
    }

    /// full: the tokenizer that tokenizer_json parses to.
    pub fn from_parsed(full: Arc<Tokenizer>, tokenizer_json: &str, stop_ids: &[u32]) -> Result<ContentEncoder> {
        Self::from_pair(HfPair::from_parsed(full, tokenizer_json)?, stop_ids)
    }

    fn from_pair(pair: HfPair, stop_ids: &[u32]) -> Result<ContentEncoder> {
        let added = pair.full.get_added_tokens_decoder();
        for token in added.values() {
            if token.content.is_empty() {
                return Err(Error::Value("The tokenizer contains an empty added token.".into()));
            }
            // The split below is plain leftmost-longest matching, which is what the tokenizer does for these flags.
            if token.normalized || token.lstrip || token.rstrip || token.single_word {
                return Err(Error::Value(format!(
                    "The added token {} needs a matching rule that RA-8 does not model.",
                    crate::qwen4::py_repr(&Value::str(&token.content))
                )));
            }
        }
        if pair.full.get_padding().is_some() || pair.full.get_truncation().is_some() {
            return Err(Error::Value(
                "encode_batch of the prompt pieces needs a tokenizer without padding or truncation.".into(),
            ));
        }
        let mut sorted: Vec<(u32, String)> = added.iter().map(|(id, t)| (*id, t.content.clone())).collect();
        sorted.sort();
        let ids: IndexMap<String, u32> = sorted.iter().map(|(id, c)| (c.clone(), *id)).collect();
        let names = sorted.into_iter().collect();
        let mut by_length: Vec<&String> = ids.keys().collect();
        // Longest first: the alternation takes the first alternative that matches at a position.
        by_length.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
        let pattern = if by_length.is_empty() {
            None
        } else {
            let alternation = by_length.iter().map(|s| regex::escape(s)).collect::<Vec<_>>().join("|");
            Some(Regex::new(&alternation).map_err(|e| Error::Tokenizer(e.to_string()))?)
        };
        Ok(ContentEncoder {
            generated_limit: GENERATED_LIMIT,
            max_copies: MAX_COPIES,
            pair,
            edges: Edges::new(ids.keys()),
            ids,
            names,
            pattern,
            stop_ids: stop_ids.iter().copied().collect(),
            generated: Mutex::new(IndexMap::new()),
        })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.pair.full
    }

    /// The same tokenizer with no added tokens: it encodes "<|im_end|>" as the characters it shows.
    pub fn text_tokenizer(&self) -> &Tokenizer {
        &self.pair.plain
    }

    /// True when the IDs of head + tail are the IDs of head and then the IDs of tail: tail starts with an added token
    /// (or is empty), and no added token can lie across the cut.
    pub fn splits_between(&self, head: &str, tail: &str) -> bool {
        let starts = |pattern: &Regex| pattern.find(tail).is_some_and(|m| m.start() == 0);
        tail.is_empty() || (self.pattern.as_ref().is_some_and(starts) && !self.edges.ends_with_head(head))
    }

    pub fn has_special(&self, text: &str) -> bool {
        self.pattern.as_ref().is_some_and(|p| p.is_match(text))
    }

    /// Every text value and key of a JSON-like value.
    fn strings<'a>(value: &'a Value, found: &mut Vec<&'a str>) {
        match value {
            Value::Str(s) => found.push(s),
            Value::Dict(d) => {
                for (k, v) in d {
                    found.push(k);
                    Self::strings(v, found);
                }
            }
            Value::List(items) => items.iter().for_each(|item| Self::strings(item, found)),
            _ => {}
        }
    }

    /// The byte ranges of text that get a sentinel, in order: each special-token string outside kept, and each edge
    /// character outside the special-token strings.
    fn marks(&self, text: &str, kept: &Kept) -> Vec<Range<usize>> {
        let Some(pattern) = &self.pattern else { return Vec::new() };
        let mut marks: Vec<Range<usize>> = pattern.find_iter(text).map(|m| m.range()).collect();
        let mut edges = self.edges.of(text);
        edges.retain(|(at, _)| !marks.iter().any(|mark| mark.contains(at)));
        if !kept.is_empty() {
            marks.retain(|mark| !kept.contains(&(mark.start, text[mark.clone()].to_string())));
        }
        if !edges.is_empty() {
            marks.extend(edges.into_iter().map(|(start, end)| start..end));
            marks.sort_unstable_by_key(|mark| mark.start);
        }
        marks
    }

    /// {special-token string or edge character: sentinel} for those that the texts hold; empty when they hold none.
    pub fn sentinels(&self, texts: &[&str]) -> Result<BTreeMap<String, char>> {
        let found: BTreeSet<&str> =
            texts.iter().flat_map(|t| self.marks(t, &Kept::new()).into_iter().map(|mark| &t[mark])).collect();
        if found.is_empty() {
            return Ok(BTreeMap::new());
        }
        let taken: HashSet<char> = texts.iter().flat_map(|t| t.chars().filter(|c| is_high(*c))).collect();
        let free: Vec<char> = (SENTINEL_FIRST..=SENTINEL_LAST)
            .filter_map(char::from_u32)
            .filter(|c| !taken.contains(c))
            .take(found.len())
            .collect();
        if free.len() < found.len() {
            return Err(Error::Value(
                "The content uses too many private-use characters (U+100000 to U+10FFFD) together with \
                 special-token text. Remove some of them."
                    .into(),
            ));
        }
        Ok(found.into_iter().map(str::to_string).zip(free).collect())
    }

    /// escape: (messages, tools) with each special-token string and edge character replaced by a sentinel, and
    /// {sentinel: string}. The lists keep their lengths, so a message part keeps its index.
    /// In an assistant message, the generated tokens of a remembered returned text stay.
    pub fn escape<M: Borrow<Value>>(&self, messages: &[M], tools: &[Value]) -> Result<Escaped> {
        let mut texts = Vec::new();
        messages.iter().map(Borrow::borrow).chain(tools).for_each(|v| Self::strings(v, &mut texts));
        let table = self.sentinels(&texts)?;
        if table.is_empty() {
            return Ok((messages.iter().map(|m| m.borrow().clone()).collect(), tools.to_vec(), BTreeMap::new()));
        }
        let messages = messages.iter().map(|m| self.replace_message(m.borrow(), &table)).collect();
        let tools = tools.iter().map(|t| self.replace(t, &table)).collect();
        Ok((messages, tools, table.into_iter().map(|(s, c)| (c, s)).collect()))
    }

    fn replace_message(&self, message: &Value, table: &BTreeMap<String, char>) -> Value {
        let Value::Dict(d) = message else { return self.replace(message, table) };
        if d.get("role").and_then(Value::as_str) != Some("assistant") {
            return self.replace(message, table);
        }
        let mut out = Dict::new();
        for (key, item) in d {
            let value = match item {
                Value::Str(s) if REPLAY_FIELDS.contains(&key.as_str()) => {
                    Value::Str(self.replace_text(s, table, &self.kept(s)))
                }
                other => self.replace(other, table),
            };
            out.insert(self.replace_text(key, table, &Kept::new()), value);
        }
        Value::Dict(out)
    }

    fn replace_text(&self, text: &str, table: &BTreeMap<String, char>, kept: &Kept) -> String {
        let mut out = String::with_capacity(text.len());
        let mut pos = 0;
        for mark in self.marks(text, kept) {
            out.push_str(&text[pos..mark.start]);
            out.push(table[&text[mark.clone()]]);
            pos = mark.end;
        }
        out.push_str(&text[pos..]);
        out
    }

    fn replace(&self, value: &Value, table: &BTreeMap<String, char>) -> Value {
        match value {
            Value::Str(s) => Value::Str(self.replace_text(s, table, &Kept::new())),
            Value::Dict(d) => Value::Dict(
                d.iter().map(|(k, v)| (self.replace_text(k, table, &Kept::new()), self.replace(v, table))).collect(),
            ),
            Value::List(items) => Value::List(items.iter().map(|v| self.replace(v, table)).collect()),
            other => other.clone(),
        }
    }

    /// encode_text: the IDs of one content text; the kept generated tokens keep their IDs, other special strings are
    /// text.
    pub fn encode_text(&self, text: &str, kept: &Kept) -> Result<Vec<u32>> {
        let table = self.sentinels(&[text])?;
        let replaced = self.replace_text(text, &table, kept);
        self.encode(&replaced, &table.into_iter().map(|(s, c)| (c, s)).collect())
    }

    fn digest(text: &str) -> [u8; 32] {
        Sha256::digest(text.as_bytes()).into()
    }

    /// remember: record one generation of a returned text. Two generations with different added tokens leave an
    /// empty set: the text is ambiguous, so it stays text.
    pub fn remember(&self, text: &str, kept: Kept) {
        let key = Self::digest(text);
        let mut generated = self.generated.lock().expect("no panic holds the lock");
        let entry = (text.len(), kept);
        let entry = match generated.get(&key) {
            Some(old) if *old != entry => (text.len(), Kept::new()),
            _ => entry,
        };
        generated.shift_remove(&key);
        generated.insert(key, entry);
        while generated.len() > self.generated_limit {
            generated.shift_remove_index(0);
        }
    }

    /// kept: the remembered generated tokens of this exact returned text; empty otherwise.
    pub fn kept(&self, text: &str) -> Kept {
        if !self.has_special(text) {
            return Kept::new();
        }
        let key = Self::digest(text);
        let mut generated = self.generated.lock().expect("no panic holds the lock");
        let Some(entry) = generated.shift_remove(&key) else { return Kept::new() };
        let kept = if entry.0 == text.len() { entry.1.clone() } else { Kept::new() };
        generated.insert(key, entry);
        kept
    }

    /// generated_strings: the special-token strings in text that the model wrote as added tokens in ids. decode is
    /// the model tokenizer's decode (stop IDs removed, special tokens kept).
    pub fn generated_strings(
        &self,
        decode: &dyn Fn(&[u32]) -> Result<String>,
        ids: &[u32],
        text: &str,
    ) -> Result<Kept> {
        let Some(pattern) = &self.pattern else { return Ok(Kept::new()) };
        let mut output = String::new();
        let mut starts: HashMap<usize, &str> = HashMap::new();
        let mut run: Vec<u32> = Vec::new();
        for token in ids.iter().copied().map(Some).chain([None]) {
            if token.is_some_and(|t| self.stop_ids.contains(&t)) {
                continue;
            }
            let name = token.and_then(|t| self.names.get(&t));
            if token.is_none() || name.is_some() {
                if !run.is_empty() {
                    output.push_str(&decode(&run)?);
                }
                run.clear();
                if let Some(name) = name {
                    starts.insert(output.len(), name);
                    output.push_str(name);
                }
            } else {
                run.extend(token);
            }
        }
        if output != decode(ids)? {
            return Ok(Kept::new()); // a character split across an added token: the pieces do not align
        }
        let matches: Vec<(usize, &str)> = pattern.find_iter(text).map(|m| (m.start(), m.as_str())).collect();
        let mut results: BTreeSet<Kept> = BTreeSet::new();
        let mut index = output.find(text);
        let mut copies = 0;
        while let Some(at) = index.filter(|_| copies < self.max_copies) {
            results.insert(
                matches
                    .iter()
                    .filter(|(offset, s)| starts.get(&(at + offset)) == Some(s))
                    .map(|(offset, s)| (*offset, s.to_string()))
                    .collect(),
            );
            copies += 1;
            let next = at + output[at..].chars().next().map_or(1, char::len_utf8);
            index = output.get(next..).and_then(|rest| rest.find(text)).map(|i| next + i);
        }
        if index.is_some() {
            return Ok(Kept::new());
        }
        Ok(if results.len() == 1 { results.into_iter().next().expect("one") } else { Kept::new() })
    }

    /// encode: the IDs of a rendered text whose content strings are sentinels. Template tokens keep their IDs; every
    /// piece between them is encoded as text after its sentinels get their strings back.
    pub fn encode(&self, text: &str, restore: &Restore) -> Result<Vec<u32>> {
        self.encode_with_cache(text, restore, None)
    }

    pub fn encode_with_cache(
        &self,
        text: &str,
        restore: &Restore,
        cache: Option<&dyn EncodingCache>,
    ) -> Result<Vec<u32>> {
        let mut pieces: Vec<Cow<'_, str>> = Vec::new();
        let mut tokens = Vec::new();
        let mut pos = 0;
        if let Some(pattern) = &self.pattern {
            for m in pattern.find_iter(text) {
                pieces.push(Cow::Borrowed(&text[pos..m.start()]));
                tokens.push(self.ids[m.as_str()]);
                pos = m.end();
            }
        }
        pieces.push(Cow::Borrowed(&text[pos..]));
        // A piece with no sentinel holds no control string: both tokenizers give it the same IDs, so requests with and
        // without a restore table share its cache entry.
        let restored: Vec<bool> = pieces
            .iter_mut()
            .map(|p| {
                let Some(text) = restore_text(p, restore) else { return false };
                *p = Cow::Owned(text);
                true
            })
            .collect();
        // Each piece between added tokens is encoded on its own, as the tokenizer does inside one encode() call.
        let tokenizer = if restore.is_empty() { &self.pair.full } else { &self.pair.plain };
        // Look up restored text, never the sentinels: the same sentinel can mean a different control
        // string on another request. Keep the original parallel batch for misses.
        let hits: Vec<_> =
            cache.map(|c| pieces.iter().zip(&restored).map(|(p, r)| c.lookup(p, !r)).collect()).unwrap_or_default();
        let hit = |index: usize| hits.get(index).and_then(Option::as_deref);
        let missing: Vec<_> = pieces
            .iter()
            .enumerate()
            .filter(|(i, p)| !p.is_empty() && hit(*i).is_none())
            .map(|(_, p)| p.as_ref())
            .collect();
        // The IDs of encode_batch, without the token texts and offsets, which this thread would only free again.
        let encoded = tokenizer.encode_batch_fast(missing, false).map_err(|e| Error::Tokenizer(e.to_string()))?;
        let mut encoded = encoded.into_iter();
        let mut ids = Vec::new();
        for (index, piece) in pieces.iter().enumerate() {
            if let Some(ids_for_piece) = hit(index) {
                ids.extend_from_slice(ids_for_piece);
            } else if !piece.is_empty() {
                let encoding = encoded.next().expect("one encoding per miss");
                let part = encoding.get_ids();
                if let Some(cache) = cache {
                    cache.remember(piece, !restored[index], part);
                }
                ids.extend_from_slice(part);
            }
            if index < tokens.len() {
                ids.push(tokens[index]);
            }
        }
        Ok(ids)
    }
}
