//! Per-token draft acceptance counters (`--draft-stats`).
//! Fully observed and acceptance-only counters use separate tables.
mod acceptance;
use crucible_chat::pyjson;
use crucible_chat::{Dict, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use super::canary::{day_start_epoch, write_day_file};
use super::{
    counts_vocab, day_file, load_day, CaptureErr, BLOCK, CLASSES, LEGACY_VOCAB, MAX_STATS_BYTES, WRITE_SECONDS,
};

pub const VERSION: i64 = 1;
pub const K: usize = 7;
pub const TOKEN_IDS_MAX: usize = 65_536;
pub const MISS_PAIRS_MAX: usize = 262_144;
pub const ROWS_MAX: usize = 2048;
pub const LIST_NAMES: [&str; 3] = ["proposed", "tested", "accepted"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedDetail {
    pub rows: Vec<[i64; 4]>,
    pub misses: Vec<[i64; 4]>,
    pub pos: [[i64; K]; 3],
    pub len_hist: [i64; K + 1],
    pub cut: i64,
    pub lookup_rounds: i64,
    pub tokens: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassStats {
    pub turns: i64,
    pub rounds: i64,
    pub lookup_rounds: i64,
    pub tokens: i64,
    pub pos: [[i64; K]; 3],
    pub len_hist: [i64; K + 1],
    pub tok: HashMap<String, [i64; 2 * K]>,
    pub miss: BTreeMap<(i64, i64), [i64; K]>,
    pub overflow: [i64; K],
    pub detail_cut: i64,
    acceptance_only: Option<acceptance::Acceptance>,
}

impl ClassStats {
    fn empty() -> Self {
        Self {
            turns: 0,
            rounds: 0,
            lookup_rounds: 0,
            tokens: 0,
            pos: [[0; K]; 3],
            len_hist: [0; K + 1],
            tok: HashMap::new(),
            miss: BTreeMap::new(),
            overflow: [0; K],
            detail_cut: 0,
            acceptance_only: None,
        }
    }

    fn to_value(&self) -> Value {
        let mut pos_dict = Dict::new();
        for (idx, name) in LIST_NAMES.iter().enumerate() {
            pos_dict.insert((*name).into(), Value::List(self.pos[idx].iter().copied().map(Value::Int).collect()));
        }
        let mut tok_keys: Vec<&String> = self.tok.keys().collect();
        tok_keys.sort();
        let mut tok_dict = Dict::new();
        for k in tok_keys {
            let row = self.tok[k];
            tok_dict.insert(k.clone(), Value::List(row.iter().copied().map(Value::Int).collect()));
        }
        let miss_list: Vec<Value> = self
            .miss
            .iter()
            .map(|(&(d, t), row)| {
                let mut v = Vec::with_capacity(2 + K);
                v.push(Value::Int(d));
                v.push(Value::Int(t));
                v.extend(row.iter().copied().map(Value::Int));
                Value::List(v)
            })
            .collect();
        let mut d = Dict::new();
        d.insert("turns".into(), Value::Int(self.turns));
        d.insert("rounds".into(), Value::Int(self.rounds));
        d.insert("lookup_rounds".into(), Value::Int(self.lookup_rounds));
        d.insert("tokens".into(), Value::Int(self.tokens));
        d.insert("pos".into(), Value::Dict(pos_dict));
        d.insert("len_hist".into(), Value::List(self.len_hist.iter().copied().map(Value::Int).collect()));
        d.insert("tok".into(), Value::Dict(tok_dict));
        d.insert("miss".into(), Value::List(miss_list));
        d.insert("overflow".into(), Value::List(self.overflow.iter().copied().map(Value::Int).collect()));
        d.insert("detail_cut".into(), Value::Int(self.detail_cut));
        if let Some(counts) = &self.acceptance_only {
            d.insert("acceptance_only".into(), counts.to_value());
        }
        Value::Dict(d)
    }
}

fn nonneg_int(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Int(n)) if *n >= 0 => Some(*n),
        _ => None,
    }
}

fn int_vec<const N: usize>(v: Option<&Value>) -> Option<[i64; N]> {
    let Value::List(items) = v? else { return None };
    if items.len() != N {
        return None;
    }
    let mut out = [0i64; N];
    for (slot, item) in out.iter_mut().zip(items.iter()) {
        *slot = nonneg_int(Some(item))?;
    }
    Some(out)
}

fn exact_int(v: &Value) -> Option<i64> {
    match v {
        Value::Int(n) => Some(*n),
        _ => None,
    }
}

/// Validate one `done` event's per-token draft counters; any bad or missing field returns `None`.
pub fn parse_detail(event: &Value) -> Option<ParsedDetail> {
    parse_detail_for(event, LEGACY_VOCAB)
}

fn parse_detail_for(event: &Value, vocab: i64) -> Option<ParsedDetail> {
    let Value::Dict(map) = event else { return None };
    let Value::List(raw_rows) = map.get("draft_tally")? else { return None };
    let Value::List(raw_misses) = map.get("draft_miss")? else { return None };
    if raw_rows.len() > ROWS_MAX || raw_misses.len() > ROWS_MAX {
        return None;
    }
    let mut rows = Vec::with_capacity(raw_rows.len());
    for item in raw_rows {
        let Value::List(r) = item else { return None };
        if r.len() != 4 {
            return None;
        }
        let (d, i, p, a) = (exact_int(&r[0])?, exact_int(&r[1])?, exact_int(&r[2])?, exact_int(&r[3])?);
        if !(0..vocab).contains(&d) || !(1..=(K as i64)).contains(&i) || a < 0 || a > p {
            return None;
        }
        rows.push([d, i, p, a]);
    }
    let mut misses = Vec::with_capacity(raw_misses.len());
    for item in raw_misses {
        let Value::List(m) = item else { return None };
        if m.len() != 4 {
            return None;
        }
        let (d, i, t, c) = (exact_int(&m[0])?, exact_int(&m[1])?, exact_int(&m[2])?, exact_int(&m[3])?);
        if !(0..vocab).contains(&d) || !(0..vocab).contains(&t) || !(1..=(K as i64)).contains(&i) || c < 1 {
            return None;
        }
        misses.push([d, i, t, c]);
    }
    let pos = [
        int_vec::<K>(map.get("draft_pos_proposed"))?,
        int_vec::<K>(map.get("draft_pos_tested"))?,
        int_vec::<K>(map.get("draft_pos_accepted"))?,
    ];
    let len_hist = int_vec::<{ K + 1 }>(map.get("draft_len_hist"))?;
    let cut = nonneg_int(map.get("draft_detail_cut"))?;
    let lookup_rounds = nonneg_int(map.get("draft_lookup_rounds"))?;
    let tokens = nonneg_int(map.get("completion_tokens"))?;
    Some(ParsedDetail { rows, misses, pos, len_hist, cut, lookup_rounds, tokens })
}

fn parse_valid_class(val: &Value, vocab: i64) -> Option<ClassStats> {
    let Value::Dict(entry) = val else { return None };
    let expected =
        ["turns", "rounds", "lookup_rounds", "tokens", "pos", "len_hist", "tok", "miss", "overflow", "detail_cut"];
    let acceptance_only = match entry.get("acceptance_only") {
        Some(v) => Some(acceptance::Acceptance::load(v, vocab)?),
        None => None,
    };
    if entry.len() != expected.len() + usize::from(acceptance_only.is_some())
        || !expected.iter().all(|k| entry.contains_key(*k))
    {
        return None;
    }
    let turns = nonneg_int(entry.get("turns"))?;
    let rounds = nonneg_int(entry.get("rounds"))?;
    let lookup_rounds = nonneg_int(entry.get("lookup_rounds"))?;
    let tokens = nonneg_int(entry.get("tokens"))?;
    let detail_cut = nonneg_int(entry.get("detail_cut"))?;

    let Value::Dict(pos_map) = entry.get("pos")? else { return None };
    if pos_map.len() != LIST_NAMES.len() || !LIST_NAMES.iter().all(|k| pos_map.contains_key(*k)) {
        return None;
    }
    let pos = [
        int_vec::<K>(pos_map.get("proposed"))?,
        int_vec::<K>(pos_map.get("tested"))?,
        int_vec::<K>(pos_map.get("accepted"))?,
    ];
    let len_hist = int_vec::<{ K + 1 }>(entry.get("len_hist"))?;
    let overflow = int_vec::<K>(entry.get("overflow"))?;

    let Value::Dict(tok_map) = entry.get("tok")? else { return None };
    if tok_map.len() > TOKEN_IDS_MAX {
        return None;
    }
    let mut tok = HashMap::with_capacity(tok_map.len());
    for (k, v) in tok_map {
        if k.is_empty() || !k.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let id: i64 = k.parse().ok()?;
        if !(0..vocab).contains(&id) {
            return None;
        }
        tok.insert(k.clone(), int_vec::<{ 2 * K }>(Some(v))?);
    }

    let Value::List(miss_list) = entry.get("miss")? else { return None };
    if miss_list.len() > MISS_PAIRS_MAX {
        return None;
    }
    let mut miss = BTreeMap::new();
    for item in miss_list {
        let row = int_vec::<{ 2 + K }>(Some(item))?;
        if row[0] >= vocab || row[1] >= vocab {
            return None;
        }
        let mut counts = [0i64; K];
        counts.copy_from_slice(&row[2..]);
        miss.insert((row[0], row[1]), counts);
    }

    Some(ClassStats {
        turns,
        rounds,
        lookup_rounds,
        tokens,
        pos,
        len_hist,
        tok,
        miss,
        overflow,
        detail_cut,
        acceptance_only,
    })
}

/// Validate a day file's text and return its per-class tables, or `None` if invalid.
pub fn read_doc(text: &str, day: &str) -> Option<BTreeMap<String, ClassStats>> {
    read_for(text, day, None)
}

fn read_for(text: &str, day: &str, expected_vocab: Option<u32>) -> Option<BTreeMap<String, ClassStats>> {
    let Value::Dict(mut doc) = pyjson::loads(text).ok()? else { return None };
    let vocab = counts_vocab(&doc)?;
    doc.shift_remove("canary");
    let expected = ["version", "day", "vocab", "block", "k", "classes"];
    if doc.len() != expected.len() || !expected.iter().all(|k| doc.contains_key(*k)) {
        return None;
    }
    if nonneg_int(doc.get("version")) != Some(VERSION)
        || doc.get("day").and_then(Value::as_str) != Some(day)
        || expected_vocab.is_some_and(|v| v != vocab)
        || nonneg_int(doc.get("block")) != Some(BLOCK)
        || nonneg_int(doc.get("k")) != Some(K as i64)
    {
        return None;
    }
    let Value::Dict(classes_map) = doc.get("classes")? else { return None };
    let mut out = BTreeMap::new();
    for (name, entry) in classes_map {
        if !CLASSES.contains(&name.as_str()) {
            return None;
        }
        out.insert(name.clone(), parse_valid_class(entry, i64::from(vocab))?);
    }
    Some(out)
}

pub struct DraftStats {
    vocab: u32,
    day: Option<String>,
    classes: BTreeMap<String, ClassStats>,
    pub last_write: f64,
    write_failed: bool,
    pub token_ids_max: usize,
    pub miss_pairs_max: usize,
}

impl Default for DraftStats {
    fn default() -> Self {
        Self::new()
    }
}

impl DraftStats {
    pub fn new() -> Self {
        Self {
            day: None,
            vocab: LEGACY_VOCAB as u32,
            classes: BTreeMap::new(),
            last_write: 0.0,
            write_failed: false,
            token_ids_max: TOKEN_IDS_MAX,
            miss_pairs_max: MISS_PAIRS_MAX,
        }
    }

    pub(super) fn defer_transition(&self, day: &str, vocab: u32, now: f64) -> bool {
        self.write_failed
            && now - self.last_write < WRITE_SECONDS
            && (self.vocab != vocab || self.day.as_deref() != Some(day))
    }

    pub(super) fn set_vocab(&mut self, dir: &Path, now: f64, vocab: u32) -> Result<(), CaptureErr> {
        if self.vocab != vocab {
            // Preserve any early records in their original file before switching vocabulary.
            self.flush(dir, now)?;
            self.day = None;
            self.classes.clear();
            self.vocab = vocab;
        }
        Ok(())
    }

    fn load(&self, dir: &Path, day: &str) -> Result<BTreeMap<String, ClassStats>, CaptureErr> {
        let p = day_file(dir, "stats", day, self.vocab);
        Ok(load_day(&p, MAX_STATS_BYTES, |text| read_for(text, day, Some(self.vocab)))?.unwrap_or_default())
    }

    pub fn record(&mut self, dir: &Path, day: &str, now: f64, cls: &str, events: &[Value]) -> Result<(), CaptureErr> {
        let vocab = i64::from(self.vocab);
        let details: Vec<_> = events.iter().filter_map(|e| parse_detail_for(e, vocab)).collect();
        let partial: Vec<_> = events
            .iter()
            .filter(|e| e.get("draft_tally").is_none())
            .filter_map(|e| acceptance::parse(e, vocab))
            .collect();
        if details.is_empty() && partial.is_empty() {
            return Ok(());
        }
        if self.day.as_deref() != Some(day) {
            self.flush(dir, now)?;
            self.classes = self.load(dir, day)?;
            self.day = Some(day.to_string());
        }
        let tok_max = self.token_ids_max;
        let miss_max = self.miss_pairs_max;
        let entry = self.classes.entry(cls.to_string()).or_insert_with(ClassStats::empty);
        entry.turns += 1;
        for d in &details {
            Self::add_detail(entry, d, tok_max, miss_max);
        }
        for d in partial {
            entry.rounds = entry.rounds.saturating_add(d.rounds);
            entry.tokens = entry.tokens.saturating_add(d.tokens);
            let counts = entry.acceptance_only.get_or_insert_default();
            entry.detail_cut = entry.detail_cut.saturating_add(d.cut).saturating_add(counts.merge(&d.counts, tok_max));
        }
        if now - self.last_write >= WRITE_SECONDS {
            self.flush(dir, now)?;
        }
        Ok(())
    }

    fn add_detail(entry: &mut ClassStats, d: &ParsedDetail, tok_max: usize, miss_max: usize) {
        entry.rounds += d.len_hist.iter().sum::<i64>();
        entry.lookup_rounds += d.lookup_rounds;
        entry.tokens += d.tokens;
        entry.detail_cut += d.cut;
        for (dst_row, src_row) in entry.pos.iter_mut().zip(d.pos.iter()) {
            for (a, b) in dst_row.iter_mut().zip(src_row.iter()) {
                *a += *b;
            }
        }
        for (a, b) in entry.len_hist.iter_mut().zip(d.len_hist.iter()) {
            *a += *b;
        }
        for &[tok_id, pos_1, prop, acc] in &d.rows {
            let key = tok_id.to_string();
            let pos = (pos_1 - 1) as usize;
            if let Some(row) = entry.tok.get_mut(&key) {
                row[pos] += prop;
                row[K + pos] += acc;
            } else if entry.tok.len() >= tok_max {
                entry.detail_cut += 1;
            } else {
                let mut row = [0i64; 2 * K];
                row[pos] = prop;
                row[K + pos] = acc;
                entry.tok.insert(key, row);
            }
        }
        for &[draft_id, pos_1, target_id, count] in &d.misses {
            let pair = (draft_id, target_id);
            let pos = (pos_1 - 1) as usize;
            if let Some(row) = entry.miss.get_mut(&pair) {
                row[pos] += count;
            } else if entry.miss.len() >= miss_max {
                entry.overflow[pos] += count;
            } else {
                let mut row = [0i64; K];
                row[pos] = count;
                entry.miss.insert(pair, row);
            }
        }
    }

    pub fn flush(&mut self, dir: &Path, now: f64) -> Result<(), CaptureErr> {
        let Some(day) = self.day.clone() else { return Ok(()) };
        // Update last_write before writing so a full disk is not retried on every turn.
        self.last_write = now;
        let mut classes_dict = Dict::new();
        for (name, entry) in &self.classes {
            classes_dict.insert(name.clone(), entry.to_value());
        }
        let mut doc = Dict::new();
        doc.insert("version".into(), Value::Int(VERSION));
        doc.insert("day".into(), Value::Str(day.clone()));
        doc.insert("vocab".into(), Value::Int(i64::from(self.vocab)));
        doc.insert("block".into(), Value::Int(BLOCK));
        doc.insert("k".into(), Value::Int(K as i64));
        doc.insert("classes".into(), Value::Dict(classes_dict));
        let start = day_start_epoch(&day)?;
        let result = write_day_file(dir, &day_file(dir, "stats", &day, self.vocab), doc, start);
        self.write_failed = result.is_err();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn miss_budget_preserves_counts_by_position(
            budget in 0usize..10, misses in prop::collection::vec((0i64..8, 1i64..=K as i64, 1i64..64), 1..48),
        ) {
            let mut stats = ClassStats::empty();
            let mut expected = [0i64; K];
            for (id, position, count) in misses {
                let detail = ParsedDetail {
                    rows: vec![], misses: vec![[id, position, id + 1, count]], pos: [[0; K]; 3],
                    len_hist: [0; K + 1], cut: 0, lookup_rounds: 0, tokens: 0,
                };
                DraftStats::add_detail(&mut stats, &detail, 0, budget);
                expected[position as usize - 1] += count;
                prop_assert!(stats.miss.len() <= budget);
            }
            for (i, total) in expected.into_iter().enumerate() {
                let kept: i64 = stats.miss.values().map(|row| row[i]).sum();
                prop_assert_eq!(kept + stats.overflow[i], total);
            }
        }
    }
}
