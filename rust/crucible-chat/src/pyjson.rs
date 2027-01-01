//! Python's json module on [Value]: json.loads (the C scanner, strict mode) and json.dumps, byte for byte.
use crate::json_scan::plain_len;
use crate::surrogates;
use crate::value::{Dict, Value};
use std::collections::BTreeSet;
use std::fmt::Write as _;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonError(pub String);

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for JsonError {}

const TOO_DEEP: &str = "maximum recursion depth exceeded while decoding a JSON document";
const TOO_MANY_NODES: &str = "JSON document exceeds the maximum node limit";
const DUPLICATE_FIELD: &str = "duplicate JSON field";
const OUTPUT_TOO_LARGE: &str = "JSON output exceeds the maximum byte limit";

/// Structural heap weight (bytes) charged per parsed JSON value when `max_structural_bytes` is set.
/// This is a limit that a client can see, so it stays when the memory layout of a [Value] gets smaller.
pub const VALUE_STRUCTURAL_BYTES: usize = 72;
const _: () = assert!(size_of::<Value>() <= VALUE_STRUCTURAL_BYTES);
/// Extra structural weight charged when a JSON array becomes non-empty (initial `Vec<Value>` capacity 4).
pub const NONEMPTY_ARRAY_OVERHEAD_BYTES: usize = 3 * VALUE_STRUCTURAL_BYTES;
/// Extra structural weight charged when a JSON object becomes non-empty (`IndexMap` and key-set tables).
pub const NONEMPTY_OBJECT_OVERHEAD_BYTES: usize = 256;
/// Extra structural weight charged per JSON object entry (bucket metadata, key string, and duplicate check).
pub const OBJECT_ENTRY_OVERHEAD_BYTES: usize = 160;

impl JsonError {
    /// The text nests deeper than MAX_DEPTH. Python 3.14 reads about 52000 levels (a C stack check), so for the
    /// depths in between its value exists and fails the 64-level check of json_values.json_value: a caller maps
    /// this error to that failure (review M1 finding M1).
    pub fn is_too_deep(&self) -> bool {
        self.0 == TOO_DEEP
    }

    /// The text exceeded `LoadLimits::max_nodes` or `LoadLimits::max_structural_bytes`.
    pub fn is_too_many_nodes(&self) -> bool {
        self.0 == TOO_MANY_NODES
    }

    /// An object contained a repeated key under `Duplicates::Refuse`.
    pub fn is_duplicate_field(&self) -> bool {
        self.0 == DUPLICATE_FIELD
    }

    /// Serialized JSON output exceeded `max_bytes` in [`dumps_with_limit`].
    pub fn is_output_too_large(&self) -> bool {
        self.0 == OUTPUT_TOO_LARGE
    }
}

/// Resource limits enforced while decoding JSON (`None`: unlimited, for trusted local files).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadLimits {
    /// Maximum JSON nodes (each parsed value plus each object entry key).
    pub max_nodes: Option<usize>,
    /// Maximum estimated structural heap bytes (container tables, `Vec` slots, and object entries;
    /// excludes string text already bounded by input length).
    pub max_structural_bytes: Option<usize>,
}

impl LoadLimits {
    /// No node or structural byte ceiling (for trusted local config and tokenizer files).
    pub const UNLIMITED: Self = LoadLimits { max_nodes: None, max_structural_bytes: None };

    /// Limit only the exact JSON node count (values plus object keys).
    pub const fn nodes(max_nodes: usize) -> Self {
        LoadLimits { max_nodes: Some(max_nodes), max_structural_bytes: None }
    }

    /// Limit both exact JSON node count and estimated structural heap bytes.
    pub const fn bounded(max_nodes: usize, max_structural_bytes: usize) -> Self {
        LoadLimits { max_nodes: Some(max_nodes), max_structural_bytes: Some(max_structural_bytes) }
    }
}

/// Shared mutable accounting state enforcing one [LoadLimits] across one or more JSON parses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadBudget {
    limits: LoadLimits,
    nodes: usize,
    structural_bytes: usize,
}

impl LoadBudget {
    pub const fn new(limits: LoadLimits) -> Self {
        LoadBudget { limits, nodes: 0, structural_bytes: 0 }
    }

    pub const fn nodes_used(&self) -> usize {
        self.nodes
    }

    pub const fn structural_bytes_used(&self) -> usize {
        self.structural_bytes
    }

    #[inline]
    fn try_charge(&mut self, nodes: usize, structural_bytes: usize) -> bool {
        if let Some(max_nodes) = self.limits.max_nodes {
            let Some(next) = self.nodes.checked_add(nodes) else { return false };
            self.nodes = next;
            if next > max_nodes {
                return false;
            }
        }
        if let Some(max_bytes) = self.limits.max_structural_bytes {
            let Some(next) = self.structural_bytes.checked_add(structural_bytes) else { return false };
            self.structural_bytes = next;
            if next > max_bytes {
                return false;
            }
        }
        true
    }
}

/// What json.loads does with a repeated object key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Duplicates {
    /// The plain json.loads: the last value wins, at the position of the first key.
    LastWins,
    /// object_pairs_hook=json_values.json_object: ValueError.
    Refuse,
}

#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    pub duplicates: Duplicates,
    /// parse_constant that raises: NaN, Infinity and -Infinity are errors.
    pub finite_only: bool,
    /// Python keeps a lone surrogate escape ("\\ud800") in a str, which a Rust String cannot hold. false: an error.
    /// true: U+FFFD in its place, and [loads_report] says that the value holds text that is not valid Unicode.
    pub replace_surrogates: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { duplicates: Duplicates::LastWins, finite_only: false, replace_surrogates: false }
    }
}

/// Python's sys.get_int_max_str_digits() default: a longer int literal is a ValueError.
const MAX_INT_DIGITS: usize = 4300;
/// The nesting that this recursive parser reads (a 2 MB thread stack holds it in a debug build). Python 3.14's C
/// scanner stops at about 52000 levels; see JsonError::is_too_deep for the depths in between.
const MAX_DEPTH: usize = 900;

pub fn loads(text: &str) -> Result<Value, JsonError> {
    loads_with(text, LoadOptions::default())
}

pub fn loads_with(text: &str, options: LoadOptions) -> Result<Value, JsonError> {
    loads_with_limits(text, options, LoadLimits::UNLIMITED)
}

pub fn loads_with_limits(text: &str, options: LoadOptions, limits: LoadLimits) -> Result<Value, JsonError> {
    loads_report_with_limits(text, options, limits).map(|(value, _)| value)
}

pub fn loads_with_budget(text: &str, options: LoadOptions, budget: &mut LoadBudget) -> Result<Value, JsonError> {
    loads_report_with_budget(text, options, budget).map(|(value, _)| value)
}

/// json.loads, and true when the value holds a lone surrogate (only with replace_surrogates): Python's value then
/// fails a later UTF-8 check (json_values.json_value).
pub fn loads_report(text: &str, options: LoadOptions) -> Result<(Value, bool), JsonError> {
    loads_report_with_limits(text, options, LoadLimits::UNLIMITED)
}

pub fn loads_report_with_limits(
    text: &str,
    options: LoadOptions,
    limits: LoadLimits,
) -> Result<(Value, bool), JsonError> {
    let mut budget = LoadBudget::new(limits);
    loads_report_with_budget(text, options, &mut budget)
}

/// Same as [loads_report_with_limits], debiting a shared [LoadBudget] across multiple parses (including failed ones).
pub fn loads_report_with_budget(
    text: &str,
    options: LoadOptions,
    budget: &mut LoadBudget,
) -> Result<(Value, bool), JsonError> {
    let (result, p) = load(Parser::new(text, options, *budget, surrogates::active()));
    *budget = p.budget;
    result.map(|value| (value, p.tainted))
}

/// What [loads_lone] found in the text.
#[derive(Clone, Debug, Default)]
pub struct LoneReport {
    /// A lone surrogate escape became a stand-in.
    pub lone: bool,
    /// The blocks (crate::surrogates::block_of) of the characters from plane 4 up that escapes give (a valid pair).
    pub blocks: BTreeSet<u32>,
}

/// json.loads of a request body whose escapes can hold lone surrogates: each one becomes its stand-in in the block at
/// base (crate::surrogates). The report names the blocks that escapes use, so the caller can check that base is free.
/// The characters of the text itself are the caller's to check (it decoded them).
pub fn loads_lone(text: &str, options: LoadOptions, base: u32) -> Result<(Value, LoneReport), JsonError> {
    loads_lone_with_limits(text, options, LoadLimits::UNLIMITED, base)
}

pub fn loads_lone_with_limits(
    text: &str,
    options: LoadOptions,
    limits: LoadLimits,
    base: u32,
) -> Result<(Value, LoneReport), JsonError> {
    let mut parser = Parser::new(text, options, LoadBudget::new(limits), Some(base));
    parser.report = Some(LoneReport::default());
    let (result, p) = load(parser);
    result.map(|value| (value, p.report.unwrap_or_default()))
}

enum DeepCheck {
    Valid,
    SyntaxError,
    TooManyNodes,
}

fn load(mut p: Parser<'_>) -> (Result<Value, JsonError>, Parser<'_>) {
    p.ws();
    let before = p.budget;
    let value = match p.value() {
        // Too deep for this parser: Python reads it when the whole text is JSON, else it is a syntax error there.
        Err(error) if error.is_too_deep() => {
            let (check, deep_budget) = valid_without_depth_limit(p.text, p.options, before, p.lone_base);
            p.budget = deep_budget;
            match check {
                DeepCheck::Valid => return (Err(error), p),
                DeepCheck::TooManyNodes => return (Err(JsonError(TOO_MANY_NODES.into())), p),
                DeepCheck::SyntaxError => {
                    return (
                        Err(JsonError(
                            "Expecting value (a syntax error past the nesting that this parser reads)".into(),
                        )),
                        p,
                    );
                }
            }
        }
        Ok(value) => value,
        Err(error) => return (Err(error), p),
    };
    p.ws();
    if p.i != p.s.len() {
        return (Err(JsonError("Extra data".into())), p);
    }
    (Ok(value), p)
}

/// Whether text is one JSON value under options (the duplicate, finite and resource-limit rules too), checked with a
/// stack in place of recursion, so any depth fits. Only for text deeper than MAX_DEPTH (round 2 of the M1 review,
/// finding M-B).
fn valid_without_depth_limit(
    text: &str,
    options: LoadOptions,
    budget: LoadBudget,
    lone_base: Option<u32>,
) -> (DeepCheck, LoadBudget) {
    let mut p = Parser::new(text, options, budget, lone_base);
    // One entry per open container: the keys of an object, or None for an array.
    let mut open: Vec<Option<ObjectKeys>> = Vec::new();
    p.ws();
    loop {
        // A value starts at p.i.
        match p.s.get(p.i) {
            Some(b'{') => {
                if !p.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return (DeepCheck::TooManyNodes, p.budget);
                }
                p.i += 1;
                p.ws();
                if p.s.get(p.i) == Some(&b'}') {
                    p.i += 1;
                } else {
                    if !p.try_charge(0, NONEMPTY_OBJECT_OVERHEAD_BYTES) {
                        return (DeepCheck::TooManyNodes, p.budget);
                    }
                    open.push(Some(ObjectKeys::default()));
                    match p.object_key(open.last_mut().and_then(Option::as_mut)) {
                        DeepCheck::Valid => continue,
                        other => return (other, p.budget),
                    }
                }
            }
            Some(b'[') => {
                if !p.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return (DeepCheck::TooManyNodes, p.budget);
                }
                p.i += 1;
                p.ws();
                if p.s.get(p.i) == Some(&b']') {
                    p.i += 1;
                } else {
                    if !p.try_charge(0, NONEMPTY_ARRAY_OVERHEAD_BYTES) {
                        return (DeepCheck::TooManyNodes, p.budget);
                    }
                    open.push(None);
                    continue;
                }
            }
            _ => match p.value() {
                Ok(_) => {}
                Err(error) if error.is_too_many_nodes() => return (DeepCheck::TooManyNodes, p.budget),
                Err(_) => return (DeepCheck::SyntaxError, p.budget),
            },
        }
        // After a value: close containers, or go on to the next item.
        loop {
            p.ws();
            let Some(top) = open.last_mut() else {
                let status = if p.i == p.s.len() { DeepCheck::Valid } else { DeepCheck::SyntaxError };
                return (status, p.budget);
            };
            match (p.s.get(p.i), top.is_some()) {
                (Some(b','), is_object) => {
                    p.i += 1;
                    p.ws();
                    if is_object {
                        match p.object_key(top.as_mut()) {
                            DeepCheck::Valid => {}
                            other => return (other, p.budget),
                        }
                    }
                    break;
                }
                (Some(b'}'), true) | (Some(b']'), false) => {
                    p.i += 1;
                    open.pop();
                }
                _ => return (DeepCheck::SyntaxError, p.budget),
            }
        }
    }
}

/// The keys of one object, compared as Python compares them. A key that held a lone surrogate reads as U+FFFD, so it
/// is compared by the code points of its escaped text: "\ud800" and "\udbff" are two keys, "\ud800" twice repeats
/// (round 3 of the M1 review, finding L-3).
#[derive(Default)]
struct ObjectKeys {
    plain: std::collections::HashSet<String, crate::exact_cache::ProcessTextState>,
    lone: std::collections::HashSet<Vec<u32>>,
}

/// The code points of the body of a valid JSON string, with lone surrogates kept (Python's str).
fn python_code_points(raw: &str) -> Vec<u32> {
    let hex = |at: usize| raw.get(at..at + 4).and_then(|h| u32::from_str_radix(h, 16).ok());
    let mut out = Vec::new();
    let mut chars = raw.char_indices();
    while let Some((at, c)) = chars.next() {
        if c != '\\' {
            out.push(u32::from(c));
            continue;
        }
        let Some((_, kind)) = chars.next() else { break };
        let code = match kind {
            'b' => 0x8,
            'f' => 0xc,
            'n' => 0xa,
            'r' => 0xd,
            't' => 0x9,
            'u' => {
                let first = hex(at + 2).unwrap_or(0);
                chars.nth(3);
                let second = raw[at + 6..].starts_with("\\u").then(|| hex(at + 8)).flatten();
                match second {
                    Some(low) if (0xd800..0xdc00).contains(&first) && (0xdc00..0xe000).contains(&low) => {
                        chars.nth(5);
                        0x10000 + ((first - 0xd800) << 10) + (low - 0xdc00)
                    }
                    _ => first,
                }
            }
            other => u32::from(other),
        };
        out.push(code);
    }
    out
}

struct Parser<'a> {
    s: &'a [u8],
    text: &'a str,
    i: usize,
    options: LoadOptions,
    budget: LoadBudget,
    depth: usize,
    tainted: bool,
    /// The block of the stand-ins of lone surrogate escapes (crate::surrogates); None: such an escape is an error
    /// (or U+FFFD with replace_surrogates, which comes first).
    lone_base: Option<u32>,
    report: Option<LoneReport>,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str, options: LoadOptions, budget: LoadBudget, lone_base: Option<u32>) -> Parser<'a> {
        Parser {
            s: text.as_bytes(),
            text,
            i: 0,
            options,
            budget,
            depth: 0,
            tainted: false,
            lone_base,
            report: None,
        }
    }

    #[inline]
    fn try_charge(&mut self, nodes: usize, structural_bytes: usize) -> bool {
        self.budget.try_charge(nodes, structural_bytes)
    }

    #[cold]
    #[inline(never)]
    fn too_many_nodes<T>() -> Result<T, JsonError> {
        Err(JsonError(TOO_MANY_NODES.into()))
    }

    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn err<T>(&self, what: &str) -> Result<T, JsonError> {
        Err(JsonError(format!("{what}: char {}", self.text[..self.i].chars().count())))
    }

    fn lit(&mut self, word: &str) -> bool {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Result<Value, JsonError> {
        let Some(&c) = self.s.get(self.i) else { return self.err("Expecting value") };
        match c {
            b'{' => {
                if !self.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return Self::too_many_nodes();
                }
                self.object()
            }
            b'[' => {
                if !self.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return Self::too_many_nodes();
                }
                self.array()
            }
            _ => self.scalar(c),
        }
    }

    /// Non-recursive JSON scalars kept out of `value()` so debug builds stay well within the 2 MiB thread stack
    /// at `MAX_DEPTH` recursion levels.
    #[inline(never)]
    fn scalar(&mut self, c: u8) -> Result<Value, JsonError> {
        match c {
            b'"' => {
                if !self.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return Self::too_many_nodes();
                }
                self.i += 1;
                Ok(Value::Str(self.string()?))
            }
            b'n' if self.lit("null") => {
                if !self.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return Self::too_many_nodes();
                }
                Ok(Value::Null)
            }
            b't' if self.lit("true") => {
                if !self.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return Self::too_many_nodes();
                }
                Ok(Value::Bool(true))
            }
            b'f' if self.lit("false") => {
                if !self.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return Self::too_many_nodes();
                }
                Ok(Value::Bool(false))
            }
            b'N' if self.lit("NaN") => {
                if !self.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return Self::too_many_nodes();
                }
                self.constant(f64::NAN)
            }
            b'I' if self.lit("Infinity") => {
                if !self.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return Self::too_many_nodes();
                }
                self.constant(f64::INFINITY)
            }
            b'-' if self.s[self.i..].starts_with(b"-Infinity") => {
                if !self.try_charge(1, VALUE_STRUCTURAL_BYTES) {
                    return Self::too_many_nodes();
                }
                self.i += 9;
                self.constant(f64::NEG_INFINITY)
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => self.err("Expecting value"),
        }
    }

    fn constant(&self, value: f64) -> Result<Value, JsonError> {
        if self.options.finite_only {
            return Err(JsonError("nonfinite JSON".into()));
        }
        Ok(Value::Float(value))
    }

    fn enter(&mut self) -> Result<(), JsonError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(JsonError(TOO_DEEP.into()));
        }
        Ok(())
    }

    fn number(&mut self) -> Result<Value, JsonError> {
        let start = self.i;
        if self.s[self.i] == b'-' {
            self.i += 1;
        }
        let digits = |p: &mut Self| {
            let b = p.i;
            while p.i < p.s.len() && p.s[p.i].is_ascii_digit() {
                p.i += 1;
            }
            p.i - b
        };
        match self.s.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                digits(self);
            }
            _ => {
                self.i = start;
                return self.err("Expecting value");
            }
        }
        let mut float = false;
        if self.s.get(self.i) == Some(&b'.') && self.s.get(self.i + 1).is_some_and(u8::is_ascii_digit) {
            self.i += 1;
            digits(self);
            float = true;
        }
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            let save = self.i;
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if digits(self) == 0 {
                self.i = save;
            } else {
                float = true;
            }
        }
        let text = &self.text[start..self.i];
        if !self.try_charge(1, VALUE_STRUCTURAL_BYTES) {
            return Self::too_many_nodes();
        }
        if float {
            return Ok(Value::Float(text.parse::<f64>().map_err(|e| JsonError(e.to_string()))?));
        }
        int_value(text)
    }

    fn string(&mut self) -> Result<String, JsonError> {
        let mut out = String::new();
        loop {
            let start = self.i;
            while self.i < self.s.len() && !matches!(self.s[self.i], b'"' | b'\\') && self.s[self.i] >= 0x20 {
                self.i += 1;
            }
            out.push_str(&self.text[start..self.i]);
            let Some(&c) = self.s.get(self.i) else { return self.err("Unterminated string starting at") };
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&e) = self.s.get(self.i) else { return self.err("Unterminated string starting at") };
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let first = self.hex4()?;
                            let code = if (0xd800..0xdc00).contains(&first) && self.s[self.i..].starts_with(b"\\u") {
                                let save = self.i;
                                self.i += 2;
                                let second = self.hex4()?;
                                if (0xdc00..0xe000).contains(&second) {
                                    0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00)
                                } else {
                                    self.i = save;
                                    first
                                }
                            } else {
                                first
                            };
                            // Python keeps a lone surrogate in a str; a Rust String cannot hold one.
                            match char::from_u32(code) {
                                Some(ch) => {
                                    if let Some(report) = self.report.as_mut().filter(|_| code >= 0x40000) {
                                        report.blocks.insert(surrogates::block_of(code));
                                    }
                                    out.push(ch)
                                }
                                None if self.options.replace_surrogates => {
                                    self.tainted = true;
                                    out.push('\u{fffd}');
                                }
                                None => match self.lone_base {
                                    Some(base) => {
                                        if let Some(report) = self.report.as_mut() {
                                            report.lone = true;
                                        }
                                        out.push(surrogates::stand_in(code, base));
                                    }
                                    None => return self.err("Lone surrogate in a JSON string (not valid Unicode)"),
                                },
                            }
                        }
                        _ => {
                            self.i -= 2;
                            return self.err("Invalid \\escape");
                        }
                    }
                }
                _ => {
                    self.i -= 1;
                    return self.err("Invalid control character at");
                }
            }
        }
    }

    /// A key, its ':' and the white space after it (valid_without_depth_limit); reports syntax errors and resource
    /// limits separately so deep invalid text never masquerades as a node-limit error.
    fn object_key(&mut self, keys: Option<&mut ObjectKeys>) -> DeepCheck {
        if self.s.get(self.i) != Some(&b'"') {
            return DeepCheck::SyntaxError;
        }
        if !self.try_charge(1, OBJECT_ENTRY_OVERHEAD_BYTES) {
            return DeepCheck::TooManyNodes;
        }
        self.i += 1;
        let Some(keys) = keys else { return DeepCheck::SyntaxError };
        let Ok((_, repeated)) = self.key(keys) else { return DeepCheck::SyntaxError };
        self.ws();
        if self.s.get(self.i) != Some(&b':') {
            return DeepCheck::SyntaxError;
        }
        self.i += 1;
        self.ws();
        if !repeated || self.options.duplicates != Duplicates::Refuse {
            DeepCheck::Valid
        } else {
            DeepCheck::SyntaxError
        }
    }

    /// The key whose body starts at self.i, and whether it repeats a key of keys (as Python compares them).
    fn key(&mut self, keys: &mut ObjectKeys) -> Result<(String, bool), JsonError> {
        let start = self.i;
        let before = std::mem::replace(&mut self.tainted, false);
        let key = self.string();
        let lone = self.tainted;
        self.tainted |= before;
        let key = key?;
        let fresh = if lone {
            keys.lone.insert(python_code_points(&self.text[start..self.i - 1]))
        } else {
            keys.plain.insert(key.clone())
        };
        Ok((key, !fresh))
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let Some(h) = self.text.get(self.i..self.i + 4) else { return self.err("Invalid \\uXXXX escape") };
        if !h.bytes().all(|b| b.is_ascii_hexdigit()) {
            return self.err("Invalid \\uXXXX escape");
        }
        self.i += 4;
        Ok(u32::from_str_radix(h, 16).expect("four hex digits"))
    }

    fn object(&mut self) -> Result<Value, JsonError> {
        self.enter()?;
        self.i += 1;
        let mut map = Dict::new();
        let mut keys = (self.options.duplicates == Duplicates::Refuse).then(ObjectKeys::default);
        self.ws();
        if self.s.get(self.i) == Some(&b'}') {
            self.i += 1;
            self.depth -= 1;
            return Ok(Value::Dict(map));
        }
        if !self.try_charge(0, NONEMPTY_OBJECT_OVERHEAD_BYTES) {
            return Self::too_many_nodes();
        }
        loop {
            if self.s.get(self.i) != Some(&b'"') {
                return self.err("Expecting property name enclosed in double quotes");
            }
            if !self.try_charge(1, OBJECT_ENTRY_OVERHEAD_BYTES) {
                return Self::too_many_nodes();
            }
            self.i += 1;
            let (key, repeated) = match keys.as_mut() {
                Some(keys) => self.key(keys)?,
                None => (self.string()?, false),
            };
            self.ws();
            if self.s.get(self.i) != Some(&b':') {
                return self.err("Expecting ':' delimiter");
            }
            self.i += 1;
            self.ws();
            let value = self.value()?;
            if repeated {
                return Err(JsonError(DUPLICATE_FIELD.into()));
            }
            // Two keys with different lone surrogates share one entry here; the value is tainted, so json_value
            // refuses it as Python does (Python checks a key before its value, so the dropped value never counts).
            map.insert(key, value);
            self.ws();
            match self.s.get(self.i) {
                Some(b',') => {
                    self.i += 1;
                    self.ws();
                }
                Some(b'}') => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(Value::Dict(map));
                }
                _ => return self.err("Expecting ',' delimiter"),
            }
        }
    }

    fn array(&mut self) -> Result<Value, JsonError> {
        self.enter()?;
        self.i += 1;
        let mut items = Vec::new();
        self.ws();
        if self.s.get(self.i) == Some(&b']') {
            self.i += 1;
            self.depth -= 1;
            return Ok(Value::List(items));
        }
        if !self.try_charge(0, NONEMPTY_ARRAY_OVERHEAD_BYTES) {
            return Self::too_many_nodes();
        }
        loop {
            items.push(self.value()?);
            self.ws();
            match self.s.get(self.i) {
                Some(b',') => {
                    self.i += 1;
                    self.ws();
                }
                Some(b']') => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(Value::List(items));
                }
                _ => return self.err("Expecting ',' delimiter"),
            }
        }
    }
}

/// A Python int from JSON integer text ("-?(0|[1-9][0-9]*)").
pub fn int_value(text: &str) -> Result<Value, JsonError> {
    let digits = text.trim_start_matches('-');
    if digits.len() > MAX_INT_DIGITS {
        return Err(JsonError("Exceeds the limit (4300 digits) for integer string conversion".into()));
    }
    if let Ok(i) = text.parse::<i64>() {
        return Ok(Value::Int(i));
    }
    Ok(Value::Big(text.to_string()))
}

/// The options of json.dumps that the server uses.
#[derive(Clone, Debug)]
pub struct DumpOptions {
    pub ensure_ascii: bool,
    pub allow_nan: bool,
    pub item_separator: String,
    pub key_separator: String,
    /// indent=N: a newline and N spaces per level (the default separators become "," and ": ").
    pub indent: Option<String>,
    pub sort_keys: bool,
}

impl DumpOptions {
    /// json.dumps(value, ensure_ascii=False): ", " and ": ".
    pub fn python(ensure_ascii: bool) -> Self {
        DumpOptions {
            ensure_ascii,
            allow_nan: true,
            item_separator: ", ".into(),
            key_separator: ": ".into(),
            indent: None,
            sort_keys: false,
        }
    }

    /// json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) (tool_stream.dumps).
    pub fn compact() -> Self {
        DumpOptions {
            ensure_ascii: false,
            allow_nan: false,
            item_separator: ",".into(),
            key_separator: ":".into(),
            indent: None,
            sort_keys: false,
        }
    }
}

/// json.dumps(value, ensure_ascii=False) with the default separators.
pub fn dumps(value: &Value) -> String {
    dumps_with(value, &DumpOptions::python(false)).expect("allow_nan: no error")
}

/// tool_stream.dumps: compact, no NaN.
pub fn dumps_compact(value: &Value) -> Result<String, JsonError> {
    dumps_with(value, &DumpOptions::compact())
}

pub fn dumps_with(value: &Value, options: &DumpOptions) -> Result<String, JsonError> {
    dumps_with_limit(value, options, usize::MAX, usize::MAX)
}

/// dumps_with at the end of out. After an error, out can hold a part of the text.
pub fn dumps_append(out: &mut String, value: &Value, options: &DumpOptions) -> Result<(), JsonError> {
    let mut writer = BoundedJsonWriter { out: std::mem::take(out), max_bytes: usize::MAX };
    let result = write_value_bounded(&mut writer, value, options, 0, usize::MAX);
    *out = writer.out;
    result
}

/// Serialize `value` as JSON while enforcing a pre-allocation byte ceiling and maximum nesting depth.
pub fn dumps_with_limit(
    value: &Value,
    options: &DumpOptions,
    max_bytes: usize,
    max_depth: usize,
) -> Result<String, JsonError> {
    let mut writer = BoundedJsonWriter { out: String::new(), max_bytes };
    write_value_bounded(&mut writer, value, options, 0, max_depth)?;
    Ok(writer.out)
}

/// The first capacity of the stack of a walk over a value: most tool schemas need no more.
pub(crate) const WALK_CAPACITY: usize = 64;

/// The bytes of dumps_compact(value), without the text. The walk keeps its own stack, so a deep value cannot overflow
/// the stack of the thread.
pub fn compact_len(value: &Value) -> Result<usize, JsonError> {
    // The brackets, and a comma before each item but the first.
    let list = |items: usize| 2 + items.saturating_sub(1);
    let mut bytes = 0;
    // The next value is at the end, so the first number that JSON cannot hold gives the error.
    let mut pending = Vec::with_capacity(WALK_CAPACITY);
    pending.push(value);
    while let Some(value) = pending.pop() {
        bytes += match value {
            Value::Null | Value::Bool(true) => 4,
            Value::Bool(false) => 5,
            Value::Int(i) => usize::from(*i < 0) + 1 + i.unsigned_abs().checked_ilog10().unwrap_or(0) as usize,
            Value::Big(digits) => digits.len(),
            Value::Float(f) if !f.is_finite() => return Err(not_compliant(*f)),
            Value::Float(f) => float_repr(*f).len(),
            Value::Str(text) => string_len(text),
            Value::List(items) => {
                pending.extend(items.iter().rev());
                list(items.len())
            }
            Value::Dict(map) => {
                pending.extend(map.values().rev());
                list(map.len()) + map.keys().map(|key| string_len(key) + 1).sum::<usize>()
            }
        };
    }
    Ok(bytes)
}

/// The bytes that write_string writes for the text without ensure_ascii.
pub fn string_len(text: &str) -> usize {
    let escapes = EscapeRuns::new(text, false).filter_map(|(_, escaped)| escaped);
    let added = |c: char| if matches!(c, '"' | '\\' | '\n' | '\r' | '\t' | '\u{8}' | '\u{c}') { 1 } else { 5 };
    2 + text.len() + escapes.map(added).sum::<usize>()
}

fn not_compliant(number: f64) -> JsonError {
    JsonError(format!("Out of range float values are not JSON compliant: {}", float_repr(number)))
}

struct BoundedJsonWriter {
    out: String,
    max_bytes: usize,
}

impl BoundedJsonWriter {
    #[inline]
    fn check_grow(&self, add: usize) -> Result<(), JsonError> {
        if self.out.len().checked_add(add).is_none_or(|n| n > self.max_bytes) {
            return Err(JsonError(OUTPUT_TOO_LARGE.into()));
        }
        Ok(())
    }

    #[inline]
    fn push_str(&mut self, s: &str) -> Result<(), JsonError> {
        self.check_grow(s.len())?;
        self.out.push_str(s);
        Ok(())
    }

    #[inline]
    fn push_char(&mut self, c: char) -> Result<(), JsonError> {
        self.check_grow(c.len_utf8())?;
        self.out.push(c);
        Ok(())
    }
}

fn newline_bounded(out: &mut BoundedJsonWriter, options: &DumpOptions, level: usize) -> Result<(), JsonError> {
    if let Some(indent) = &options.indent {
        let total = indent.len().checked_mul(level).and_then(|n| n.checked_add(1)).ok_or_else(|| {
            JsonError(OUTPUT_TOO_LARGE.into())
        })?;
        out.check_grow(total)?;
        out.out.push('\n');
        for _ in 0..level {
            out.out.push_str(indent);
        }
    }
    Ok(())
}

fn write_value_bounded(
    out: &mut BoundedJsonWriter,
    value: &Value,
    options: &DumpOptions,
    level: usize,
    max_depth: usize,
) -> Result<(), JsonError> {
    if level > max_depth {
        return Err(JsonError(TOO_DEEP.into()));
    }
    match value {
        Value::Null => out.push_str("null")?,
        Value::Bool(true) => out.push_str("true")?,
        Value::Bool(false) => out.push_str("false")?,
        Value::Int(i) => {
            let text = i.to_string();
            out.push_str(&text)?;
        }
        Value::Big(s) => out.push_str(s)?,
        Value::Float(f) => {
            if !f.is_finite() {
                if !options.allow_nan {
                    return Err(not_compliant(*f));
                }
                out.push_str(if f.is_nan() {
                    "NaN"
                } else if *f > 0.0 {
                    "Infinity"
                } else {
                    "-Infinity"
                })?;
            } else {
                let text = float_repr(*f);
                out.push_str(&text)?;
            }
        }
        Value::Str(s) => write_string_bounded(out, s, options.ensure_ascii)?,
        Value::List(items) => {
            if items.is_empty() {
                out.push_str("[]")?;
                return Ok(());
            }
            out.push_char('[')?;
            newline_bounded(out, options, level + 1)?;
            for (k, item) in items.iter().enumerate() {
                if k > 0 {
                    out.push_str(&options.item_separator)?;
                    newline_bounded(out, options, level + 1)?;
                }
                write_value_bounded(out, item, options, level + 1, max_depth)?;
            }
            newline_bounded(out, options, level)?;
            out.push_char(']')?;
        }
        Value::Dict(map) => {
            if map.is_empty() {
                out.push_str("{}")?;
                return Ok(());
            }
            out.push_char('{')?;
            newline_bounded(out, options, level + 1)?;
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            if options.sort_keys {
                entries.sort_by(|a, b| surrogates::py_cmp(a.0, b.0));
            }
            for (k, (key, item)) in entries.into_iter().enumerate() {
                if k > 0 {
                    out.push_str(&options.item_separator)?;
                    newline_bounded(out, options, level + 1)?;
                }
                write_string_bounded(out, key, options.ensure_ascii)?;
                out.push_str(&options.key_separator)?;
                write_value_bounded(out, item, options, level + 1, max_depth)?;
            }
            newline_bounded(out, options, level)?;
            out.push_char('}')?;
        }
    }
    Ok(())
}

fn write_string_bounded(out: &mut BoundedJsonWriter, s: &str, ensure_ascii: bool) -> Result<(), JsonError> {
    out.push_char('"')?;
    for (plain, escaped) in EscapeRuns::new(s, ensure_ascii) {
        out.push_str(plain)?;
        if let Some(c) = escaped {
            write_escape(&mut out.out, c);
            out.check_grow(0)?;
        }
    }
    out.push_char('"')
}

/// A JSON string as Python writes it: ensure_ascii escapes every non-ASCII character as \uXXXX (lowercase hex, a
/// surrogate pair above U+FFFF); both modes escape the quote, the backslash and the control characters below 0x20.
pub fn write_string(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for (plain, escaped) in EscapeRuns::new(s, ensure_ascii) {
        out.push_str(plain);
        if let Some(c) = escaped {
            write_escape(out, c);
        }
    }
    out.push('"');
}

/// The parts of a text for a JSON string: each run that stays as it is, with the character after it that needs an
/// escape (None: the text ends).
struct EscapeRuns<'a> {
    rest: &'a str,
    ensure_ascii: bool,
}

impl<'a> EscapeRuns<'a> {
    fn new(text: &'a str, ensure_ascii: bool) -> Self {
        Self { rest: text, ensure_ascii }
    }
}

impl<'a> Iterator for EscapeRuns<'a> {
    type Item = (&'a str, Option<char>);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        // Each byte below 0x80 is a character of its own, and the first byte of any other character is above 0x7e.
        let (plain, rest) = self.rest.split_at(plain_len(self.rest.as_bytes(), self.ensure_ascii));
        let mut chars = rest.chars();
        let escaped = chars.next();
        self.rest = chars.as_str();
        Some((plain, escaped))
    }
}

/// The JSON escape of a character that needs one.
fn write_escape(out: &mut String, c: char) {
    match c {
        '"' => out.push_str("\\\""),
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        '\u{8}' => out.push_str("\\b"),
        '\u{c}' => out.push_str("\\f"),
        c => {
            let code = c as u32;
            let _ = if code <= 0xffff {
                write!(out, "\\u{code:04x}")
            } else if let Some(unit) = surrogates::unit(c) {
                // A stand-in of a lone surrogate (crate::surrogates): Python writes the surrogate.
                write!(out, "\\u{unit:04x}")
            } else {
                let v = code - 0x10000;
                write!(out, "\\u{:04x}\\u{:04x}", 0xd800 + (v >> 10), 0xdc00 + (v & 0x3ff))
            };
        }
    }
}

/// Python's repr(float): the shortest digits that read back exactly; exponent form when the decimal point is more
/// than 16 places right of the first digit or 4 or more places left of it ("1e+16", "1e-05"), else ".0" for a whole
/// number.
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // Rust's {:e} gives the shortest round-trip digits: "d.ddde[-]x".
    let sci = format!("{:e}", f.abs());
    let (mantissa, exp) = sci.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent number");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let decpt = exp + 1; // the value is 0.DIGITS x 10^decpt
    let sign = if f < 0.0 { "-" } else { "" };
    let n = digits.len() as i32;
    if decpt <= -4 || decpt > 16 {
        let rest = &digits[1..];
        let e = decpt - 1;
        let esign = if e < 0 { '-' } else { '+' };
        let frac = if rest.is_empty() { String::new() } else { format!(".{rest}") };
        return format!("{sign}{}{frac}e{esign}{:02}", &digits[..1], e.abs());
    }
    if decpt <= 0 {
        return format!("{sign}0.{}{digits}", "0".repeat((-decpt) as usize));
    }
    if decpt >= n {
        return format!("{sign}{digits}{}.0", "0".repeat((decpt - n) as usize));
    }
    let (a, b) = digits.split_at(decpt as usize);
    format!("{sign}{a}.{b}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::properties::with_small_stack;
    use proptest::prelude::*;

    /// json.encoder.py_encode_basestring(_ascii), one character at a time.
    fn escaped_by_character(text: &str, ensure_ascii: bool) -> String {
        let mut out = String::from('"');
        for c in text.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if c < ' ' || (ensure_ascii && c > '~') => {
                    for unit in c.encode_utf16(&mut [0; 2]) {
                        out.push_str(&format!("\\u{unit:04x}"));
                    }
                }
                c => out.push(c),
            }
        }
        out + "\""
    }

    proptest! {
        #[test]
        fn a_string_has_the_escapes_of_each_character(
            parts in prop::collection::vec(prop_oneof![
                any::<char>().prop_map(String::from),
                (0u8..0x82).prop_map(|c| char::from(c).to_string()),
                "[a-z ]{0,20}",
            ], 0..30),
            ensure_ascii in any::<bool>(),
        ) {
            let text = parts.concat();
            let expected = escaped_by_character(&text, ensure_ascii);
            let mut out = String::from("before");
            write_string(&mut out, &text, ensure_ascii);
            prop_assert_eq!(&out["before".len()..], &expected);
            let options = DumpOptions { ensure_ascii, ..DumpOptions::compact() };
            let value = Value::Str(text);
            let mut out = String::from("before");
            dumps_append(&mut out, &value, &options).unwrap();
            prop_assert_eq!(&out["before".len()..], &expected);
            // The limit holds for the last byte of an escape too.
            for limit in 0..=expected.len() {
                let limited = dumps_with_limit(&value, &options, limit, 0).map_err(|e| e.is_output_too_large());
                prop_assert_eq!(limited, if limit < expected.len() { Err(true) } else { Ok(expected.clone()) });
            }
        }
    }

    #[test]
    fn float_repr_matches_python() {
        let cases = [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1.5e16, "1.5e+16"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (123456789.125, "123456789.125"),
            (-2.5e-7, "-2.5e-07"),
            (1e300, "1e+300"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (100.0, "100.0"),
            (-0.0, "-0.0"),
            (9007199254740993.0, "9007199254740992.0"),
        ];
        for (f, want) in cases {
            assert_eq!(float_repr(f), want, "{f}");
        }
    }

    #[test]
    fn loads_and_dumps_round_trip_python_forms() {
        let text = r#"{"b": [1, 2.0, -0, 1e2, 12345678901234567890123], "a": {"x": null, "y": true}, "s": "\u00e9\ud83d\ude00\n"}"#;
        let v = loads(text).unwrap();
        assert_eq!(
            dumps(&v),
            "{\"b\": [1, 2.0, 0, 100.0, 12345678901234567890123], \"a\": {\"x\": null, \"y\": true}, \"s\": \"\u{e9}\u{1f600}\\n\"}"
        );
        let ascii = dumps_with(&v, &DumpOptions::python(true)).unwrap();
        assert!(ascii.contains("\\u00e9\\ud83d\\ude00\\n"), "{ascii}");
        assert!(loads("[1,]").is_err());
        assert!(loads("01").is_err());
        assert!(loads("\"a\tb\"").is_err());
        assert!(loads(" [NaN, -Infinity] ").is_ok());
        let strict = LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: false };
        assert!(loads_with("NaN", strict).is_err());
        assert!(loads_with("{\"a\":1,\"a\":2}", strict).is_err());
        let last = loads("{\"a\":1,\"b\":0,\"a\":2}").unwrap();
        assert_eq!(dumps(&last), "{\"a\": 2, \"b\": 0}");
    }

    const BODY: LoadOptions =
        LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: false };

    #[test]
    fn a_lone_surrogate_gets_a_stand_in_and_writes_back_as_python_does() {
        let _scope = crate::surrogates::Scope::request();
        let text = r#"{"\ud800": ["\udc00\ud800", "\ud83d\ude00", "\uDBFFx", "\ud83d"], "a": 1}"#;
        let (value, report) = loads_lone(text, BODY, 0xFF800).unwrap();
        assert!(report.lone);
        assert!(report.blocks.is_empty(), "U+1F600 lies below plane 4");
        crate::surrogates::set(Some(0xFF800));
        assert_eq!(
            dumps_with(&value, &DumpOptions::python(true)).unwrap(),
            r#"{"\ud800": ["\udc00\ud800", "\ud83d\ude00", "\udbffx", "\ud83d"], "a": 1}"#
        );
        // Python sorts a surrogate below U+E000 and above ASCII.
        let sorted = DumpOptions { sort_keys: true, ..DumpOptions::python(true) };
        let keys = loads_lone(r#"{"\ue000": 1, "\ud800": 2, "z": 3}"#, BODY, 0xFF800).unwrap().0;
        assert_eq!(dumps_with(&keys, &sorted).unwrap(), r#"{"z": 3, "\ud800": 2, "\ue000": 1}"#);
        // The same surrogate twice repeats a key; two surrogates are two keys.
        assert!(loads_lone(r#"{"\ud800": 1, "\ud800": 2}"#, BODY, 0xFF800).is_err());
        assert!(loads_lone(r#"{"\ud800": 1, "\udbff": 2}"#, BODY, 0xFF800).is_ok());
        // A JSON reply of the test RPC under the active block reads its escapes back.
        assert_eq!(loads(r#""\ud800""#).unwrap().as_str(), Some("\u{FF800}"));
    }

    #[test]
    fn the_report_names_the_blocks_that_escapes_use() {
        let (_, report) = loads_lone(r#"["\udbbe\udc00", "\ud800\udc00"]"#, BODY, 0xFF800).unwrap();
        assert!(!report.lone);
        assert!(report.blocks.contains(&0xFF800));
        assert!(!report.blocks.contains(&0x10000), "only blocks from plane 4 up");
    }

    #[test]
    fn without_a_block_a_lone_surrogate_stays_an_error() {
        let _scope = crate::surrogates::Scope::request();
        assert!(loads(r#""\ud800""#).is_err());
        assert!(loads_with(r#""\ud800""#, BODY).is_err());
    }

    #[test]
    fn node_limit_enforces_exact_counts_and_syntax_precedence() {
        let cases = [
            ("0", 1usize),
            ("null", 1),
            ("true", 1),
            ("\"abc\"", 1),
            ("[]", 1),
            ("{}", 1),
            ("[0]", 2),
            ("{\"\":0}", 3),
            ("{\"a\":[1,2]}", 5),
            ("{\"a\":1,\"a\":2}", 5),
        ];
        for (text, exact) in cases {
            assert!(loads_with_limits(text, LoadOptions::default(), LoadLimits::nodes(exact)).is_ok(), "{text}");
            let err = loads_with_limits(text, LoadOptions::default(), LoadLimits::nodes(exact - 1)).unwrap_err();
            assert!(err.is_too_many_nodes(), "{text}: {err}");
        }
        for bad in ["", "   ", "-x", "@"] {
            let err = loads_with_limits(bad, LoadOptions::default(), LoadLimits::nodes(0)).unwrap_err();
            assert!(!err.is_too_many_nodes(), "{bad}: {err}");
        }
    }

    #[test]
    fn structural_byte_limit_stops_container_amplification_while_allowing_large_strings() {
        let big_str = format!(r#"{{"text":"{}"}}"#, "a".repeat(256 * 1024));
        // 1 dict + nonempty overhead + 1 entry + 1 string = 72 + 256 + 160 + 72 = 560 structural bytes.
        let limits = LoadLimits::bounded(100, 1024);
        assert!(loads_with_limits(&big_str, BODY, limits).is_ok());

        let one_key_item = r#"{"":0}"#;
        let flood = format!("[{}]", [one_key_item; 10].join(","));
        // 10 items x 560 B + array overhead (72 + 216) = 5,888 structural bytes, 31 nodes.
        let err = loads_with_limits(&flood, BODY, LoadLimits::bounded(1000, 2048)).unwrap_err();
        assert!(err.is_too_many_nodes(), "{err}");
    }

    /// The deepest value that the parser reads needs no more stack than a flat one. A recursive walk overflows this one.
    #[test]
    fn the_compact_length_of_the_deepest_value_needs_a_small_stack() {
        let nested = |open: &str, close: &str| {
            let text = format!("{}1.5{}", open.repeat(MAX_DEPTH), close.repeat(MAX_DEPTH));
            (loads(&text).unwrap(), text.len())
        };
        for (value, bytes) in [nested("[", "]"), nested(r#"{"é":"#, "}")] {
            assert_eq!(with_small_stack(|| compact_len(&value)), Ok(bytes));
        }
    }

    #[test]
    fn deep_nesting_enforces_node_limits_in_iterative_validator() {
        let depth = 905usize;
        let deep = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
        // 906 nodes total: within 1,000 nodes -> too deep; below 906 -> too many nodes.
        let err_deep = loads_with_limits(&deep, BODY, LoadLimits::nodes(1000)).unwrap_err();
        assert!(err_deep.is_too_deep(), "{err_deep}");
        let err_nodes = loads_with_limits(&deep, BODY, LoadLimits::nodes(905)).unwrap_err();
        assert!(err_nodes.is_too_many_nodes(), "{err_nodes}");
    }

    #[test]
    fn shared_load_budget_accumulates_across_parses_and_fails_closed_on_overflow() {
        let mut budget = LoadBudget::new(LoadLimits::nodes(6));
        assert!(loads_with_budget(r#"{"a":1}"#, BODY, &mut budget).is_ok());
        assert_eq!(budget.nodes_used(), 3);
        // Failed truncated parse still debits the shared budget.
        assert!(loads_with_budget(r#"{"b":2"#, BODY, &mut budget).is_err());
        assert_eq!(budget.nodes_used(), 6);
        let err = loads_with_budget("0", BODY, &mut budget).unwrap_err();
        assert!(err.is_too_many_nodes(), "{err}");

        // L-1: checked_add fails closed when counters would overflow usize::MAX.
        let mut max_nodes_budget =
            LoadBudget { limits: LoadLimits::nodes(usize::MAX), nodes: usize::MAX, structural_bytes: 0 };
        let err = loads_with_budget("0", BODY, &mut max_nodes_budget).unwrap_err();
        assert!(err.is_too_many_nodes(), "{err}");

        let mut max_bytes_budget = LoadBudget {
            limits: LoadLimits::bounded(usize::MAX, usize::MAX),
            nodes: 0,
            structural_bytes: usize::MAX,
        };
        let err = loads_with_budget("0", BODY, &mut max_bytes_budget).unwrap_err();
        assert!(err.is_too_many_nodes(), "{err}");
    }
}
