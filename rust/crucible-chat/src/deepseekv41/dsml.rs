//! Spaced DSML markup scanner, JSON-schema typed parameter coercion, whole-reply parser,
//! incremental chunk-split-invariant streaming extractor, and `ToolOutput`/`ToolCallStream`
//! (`Flavor::DeepseekV41`) integration.
use crate::deepseekv41::{DSML, EOS, THINK_END};
use crate::pyjson::{self, DumpOptions, Duplicates, LoadOptions};
use crate::pystr;
use crate::tools::frame::Definitions;
use crate::tools::output::{call_value, pass_name, tool_calls_delta, unchecked, Soft};
use crate::tools::schema::{json_value, matches, nested_past_limit, resolve, TypeSet, WorkBudget};
use crate::tools::{dict_get, malformed, new_call_id, ToolError, ToolResult, EMPTY_DICT};
use crate::value::{Dict, Value};
use regex::Regex;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

pub(crate) mod respell;

const MARK: &str = "<\u{ff5c}DSML\u{ff5c}";
const MARK_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c}";
const BLOCK_NAMES: [&str; 3] = ["calls", "tool_calls", "function_calls"];
const BLOCK_OPEN_TAILS: [&str; 3] = ["calls>", "tool_calls>", "function_calls>"];
const MAX_ATTR_NAME_CHARS: usize = 256;
const MAX_TAG_SPACE: usize = 64;
// Maximum byte length of `</｜DSML｜\s?parameter>` (12 + 4-byte Unicode space + 10 = 26).
const PARAM_CLOSE_LOOKBACK: usize = MARK_CLOSE.len() + 4 + "parameter>".len();

fn floor_char_boundary(s: &str, i: usize) -> usize {
    let mut pos = i.min(s.len());
    while pos > 0 && !s.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

/// Scan a quoted DSML attribute value (`name="..."`), rejecting structural delimiters and newlines
/// and enforcing [`MAX_ATTR_NAME_CHARS`] Unicode scalar values so malformed tags fail fast instead
/// of stalling on `Probe::More`.
fn scan_attr_name(t: &str, start: usize, allow_empty: bool) -> Probe<(usize, &str)> {
    let mut chars = 0usize;
    for (off, ch) in t[start..].char_indices() {
        if ch == '"' {
            if off == 0 && !allow_empty {
                return Probe::No;
            }
            return Probe::Ok((start + off, &t[start..start + off]));
        }
        if matches!(ch, '<' | '>' | '\r' | '\n') {
            return Probe::No;
        }
        chars += 1;
        if chars > MAX_ATTR_NAME_CHARS {
            return Probe::No;
        }
    }
    Probe::More
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvokeHead {
    pub span: Span,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamHead {
    pub start: usize,
    pub end: usize,
    pub name: String,
    pub is_string: bool,
    pub tag: ParamTag,
}

/// How a parameter tag gives the type of its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamTag {
    /// The form of the template: `string="true"` or `string="false"`.
    Typed,
    /// No string attribute.
    Untyped,
    /// A colon in place of the attribute and the ">", as in JSON.
    Colon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Got {
    Ok,
    No,
    More,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Step {
    got: Got,
    at: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Probe<T> {
    Ok(T),
    No,
    More,
}

fn first_space_len(s: &str, at: usize) -> usize {
    s.get(at..).and_then(|rest| rest.chars().next()).filter(|&c| pystr::is_space(c)).map_or(0, char::len_utf8)
}

fn skip_spaces(s: &str, mut at: usize) -> Option<usize> {
    let start = at;
    while let Some(ch) = s.get(at..).and_then(|r| r.chars().next()) {
        if !pystr::is_space(ch) {
            break;
        }
        at += ch.len_utf8();
        if at - start > MAX_TAG_SPACE {
            return None;
        }
    }
    Some(at)
}

fn mark_at(s: &str, i: usize, close: bool) -> Option<usize> {
    let m = if close { MARK_CLOSE } else { MARK };
    s.get(i..)?.starts_with(m).then_some(i + m.len())
}

fn spaced_word(s: &str, at: usize, names: &[&str]) -> Option<usize> {
    let sp = first_space_len(s, at);
    let starts = if sp > 0 { [at + sp, at] } else { [at, at] };
    let count = if sp > 0 { 2 } else { 1 };
    for &from in &starts[..count] {
        if let Some(rest) = s.get(from..) {
            for &name in names {
                if rest.starts_with(name) {
                    return Some(from + name.len());
                }
            }
        }
    }
    None
}

fn word_step(t: &str, at: usize, w: &str) -> Step {
    let have = &t[at..];
    if have.starts_with(w) {
        return Step { got: Got::Ok, at: at + w.len() };
    }
    if have.len() < w.len() && w.starts_with(have) {
        Step { got: Got::More, at: 0 }
    } else {
        Step { got: Got::No, at: 0 }
    }
}

fn spaced_step(t: &str, at: usize, names: &[&str]) -> Step {
    if at >= t.len() {
        return Step { got: Got::More, at: 0 };
    }
    let sp = first_space_len(t, at);
    let mut more = false;
    for &name in names {
        let st = word_step(t, at + sp, name);
        if st.got == Got::Ok {
            return st;
        }
        more |= st.got == Got::More;
    }
    if sp > 0 {
        for &name in names {
            let st = word_step(t, at, name);
            if st.got == Got::Ok {
                return st;
            }
        }
    }
    Step { got: if more { Got::More } else { Got::No }, at: 0 }
}

fn spaced_char(t: &str, at: usize, plus: bool, c: u8) -> Step {
    let Some(sp) = skip_spaces(t, at) else {
        return Step { got: Got::No, at: 0 };
    };
    if sp >= t.len() {
        return Step { got: Got::More, at: 0 };
    }
    if plus && sp == at {
        return Step { got: Got::No, at: 0 };
    }
    if t.as_bytes()[sp] == c {
        Step { got: Got::Ok, at: sp + 1 }
    } else {
        Step { got: Got::No, at: 0 }
    }
}

fn spaced_then(t: &str, at: usize, w: &str) -> Step {
    let Some(sp) = skip_spaces(t, at) else {
        return Step { got: Got::No, at: 0 };
    };
    if sp >= t.len() {
        return Step { got: Got::More, at: 0 };
    }
    if sp == at {
        return Step { got: Got::No, at: 0 };
    }
    word_step(t, sp, w)
}

/// Find the first `<｜DSML｜\s?(calls|tool_calls|function_calls)>` (or `</...>` when `close`) in `s[from..to]`.
pub fn block_tag(s: &str, from: usize, to: usize, close: bool) -> Option<Span> {
    if from > to || to > s.len() || !s.is_char_boundary(from) || !s.is_char_boundary(to) {
        return None;
    }
    let t = &s[..to];
    let mark = if close { MARK_CLOSE } else { MARK };
    let mut i = from;
    while let Some(rel) = t[i..].find(mark) {
        let p = i + rel;
        let after_mark = mark_at(t, p, close)?;
        if let Some(end_name) = spaced_word(t, after_mark, &BLOCK_NAMES) {
            if t.as_bytes().get(end_name) == Some(&b'>') {
                return Some(Span { start: p, end: end_name + 1 });
            }
        }
        i = p + mark.len();
    }
    None
}

/// Probe `<｜DSML｜\s?(calls|tool_calls|function_calls)>` (or closing tag) at exact byte offset `p`.
pub(crate) fn block_tag_at(t: &str, p: usize, close: bool) -> Probe<Span> {
    let Some(after_mark) = mark_at(t, p, close) else { return Probe::No };
    let st = spaced_step(t, after_mark, &BLOCK_OPEN_TAILS);
    match st.got {
        Got::Ok => Probe::Ok(Span { start: p, end: st.at }),
        Got::More => Probe::More,
        Got::No => Probe::No,
    }
}

/// Probe `<｜DSML｜\s?invoke\s+name="([^"]*)"\s*>` at exact byte offset `p`.
pub(crate) fn invoke_at(t: &str, p: usize) -> Probe<InvokeHead> {
    let Some(n) = mark_at(t, p, false) else { return Probe::No };
    let e = spaced_step(t, n, &["invoke"]);
    if e.got != Got::Ok {
        return if e.got == Got::More { Probe::More } else { Probe::No };
    }
    let q = spaced_then(t, e.at, "name=\"");
    if q.got != Got::Ok {
        return if q.got == Got::More { Probe::More } else { Probe::No };
    }
    let (close, name) = match scan_attr_name(t, q.at, false) {
        Probe::Ok(found) => found,
        Probe::More => return Probe::More,
        Probe::No => return Probe::No,
    };
    let gt = spaced_char(t, close + 1, false, b'>');
    if gt.got != Got::Ok {
        return if gt.got == Got::More { Probe::More } else { Probe::No };
    }
    Probe::Ok(InvokeHead { span: Span { start: p, end: gt.at }, name: name.to_string() })
}

/// Probe `</｜DSML｜\s?invoke>` at exact byte offset `p`.
pub(crate) fn invoke_end_at(t: &str, p: usize) -> Probe<Span> {
    let Some(n) = mark_at(t, p, true) else { return Probe::No };
    let st = spaced_step(t, n, &["invoke>"]);
    match st.got {
        Got::Ok => Probe::Ok(Span { start: p, end: st.at }),
        Got::More => Probe::More,
        Got::No => Probe::No,
    }
}

/// Probe `<｜DSML｜\s?parameter\s+name="([^"]*)"\s+string="(true|false)"\s*>` at exact byte offset `p`.
/// respelled: the tag can also lack the string attribute, or have a colon in place of it and the ">".
pub(crate) fn param_head_at(t: &str, p: usize, respelled: bool) -> Probe<ParamHead> {
    let Some(n) = mark_at(t, p, false) else { return Probe::No };
    let e = spaced_step(t, n, &["parameter"]);
    if e.got != Got::Ok {
        return if e.got == Got::More { Probe::More } else { Probe::No };
    }
    let q = spaced_then(t, e.at, "name=\"");
    if q.got != Got::Ok {
        return if q.got == Got::More { Probe::More } else { Probe::No };
    }
    let (close, name) = match scan_attr_name(t, q.at, false) {
        Probe::Ok(found) => found,
        Probe::More => return Probe::More,
        Probe::No => return Probe::No,
    };
    let v = spaced_then(t, close + 1, "string=\"");
    if respelled && v.got == Got::No {
        for (end, tag) in [(b'>', ParamTag::Untyped), (b':', ParamTag::Colon)] {
            let step = spaced_char(t, close + 1, false, end);
            if step.got == Got::Ok {
                return Probe::Ok(ParamHead { start: p, end: step.at, name: name.to_string(), is_string: false, tag });
            }
        }
    }
    if v.got != Got::Ok {
        return if v.got == Got::More { Probe::More } else { Probe::No };
    }
    let yes = word_step(t, v.at, "true\"");
    let no = word_step(t, v.at, "false\"");
    let flag = if yes.got == Got::Ok {
        yes
    } else if no.got == Got::Ok {
        no
    } else if yes.got == Got::More || no.got == Got::More {
        return Probe::More;
    } else {
        return Probe::No;
    };
    let gt = spaced_char(t, flag.at, false, b'>');
    if gt.got != Got::Ok {
        return if gt.got == Got::More { Probe::More } else { Probe::No };
    }
    let is_string = yes.got == Got::Ok;
    Probe::Ok(ParamHead { start: p, end: gt.at, name: name.to_string(), is_string, tag: ParamTag::Typed })
}

/// A token stream gives the absolute byte offsets of the DSML and thinking-end controls.
/// Text-only input has no offsets and matches tags by spelling, as in Recipe 0.2.
#[derive(Clone, Copy, Default)]
pub(crate) struct Markers<'a> {
    controls: Option<&'a [usize]>,
    base: usize,
    /// Parameter tags can be respelled (param_head_at).
    respelled: bool,
}

impl Markers<'_> {
    pub(crate) fn at(self, index: usize) -> bool {
        self.controls.is_none_or(|controls| controls.binary_search(&(self.base + index)).is_ok())
    }

    pub(crate) fn respelled(self) -> Self {
        Self { respelled: true, ..self }
    }

    fn after(self, count: usize) -> Self {
        Self { base: self.base + count, ..self }
    }
}

/// Find the first `</｜DSML｜\s?parameter>` in `t[from..]`.
pub fn param_close(t: &str, from: usize) -> Option<Span> {
    marked_param_close(t, from, Markers::default())
}

fn marked_param_close(t: &str, from: usize, markers: Markers<'_>) -> Option<Span> {
    if from > t.len() || !t.is_char_boundary(from) {
        return None;
    }
    let mut i = from;
    while let Some(rel) = t[i..].find(MARK_CLOSE) {
        let p = i + rel;
        let after_mark = mark_at(t, p, true)?;
        if markers.at(p + 2) {
            if let Some(end) = spaced_word(t, after_mark, &["parameter>"]) {
                return Some(Span { start: p, end });
            }
        }
        i = p + MARK_CLOSE.len();
    }
    None
}

/// Byte length of the longest proper prefix of `tag` that `text` ends with.
pub fn partial_suffix(text: &str, tag: &str) -> usize {
    let cap = tag.len().saturating_sub(1).min(text.len());
    for k in (1..=cap).rev() {
        let start = text.len() - k;
        if text.is_char_boundary(start) && tag.starts_with(&text[start..]) {
            return k;
        }
    }
    0
}

/// Byte length of the partial opening tag and any newlines that can precede it.
pub fn hold_block_open(text: &str) -> usize {
    let marker = text
        .rfind('<')
        .filter(|&at| MARK.starts_with(&text[at..]) || matches!(block_tag_at(text, at, false), Probe::More));
    text.len() - text[..marker.unwrap_or(text.len())].trim_end_matches('\n').len()
}

// ---- JSON-schema typed parameter coercion (matches tool_types.zig) ----

fn type_of_value(v: &Value) -> TypeSet {
    let name = match v {
        Value::Bool(_) => "boolean",
        Value::Int(_) | Value::Big(_) => "integer",
        Value::Float(_) => "number",
        Value::Str(_) => "string",
        Value::List(_) => "array",
        Value::Dict(_) => "object",
        Value::Null => "null",
    };
    TypeSet::of(name).expect("valid JSON type name")
}

const MAX_SCHEMA_TYPE_STEPS: usize = 4096;

struct SchemaTypeWalker<'a> {
    root: Option<&'a Value>,
    memo: HashMap<usize, Option<TypeSet>>,
    active: HashSet<usize>,
    steps: usize,
    depth_cut: bool,
}

impl<'a> SchemaTypeWalker<'a> {
    fn new(root: Option<&'a Value>) -> Self {
        Self { root, memo: HashMap::new(), active: HashSet::new(), steps: 0, depth_cut: false }
    }

    fn walk(&mut self, prop: &'a Value, depth: usize, budget: &mut WorkBudget) -> ToolResult<Option<TypeSet>> {
        if depth > 64 {
            self.depth_cut = true;
            return Ok(None);
        }
        if self.steps >= MAX_SCHEMA_TYPE_STEPS {
            return Ok(None);
        }
        self.steps += 1;
        let orig_key = prop as *const Value as usize;
        if let Some(&cached) = self.memo.get(&orig_key) {
            return Ok(cached);
        }
        if !self.active.insert(orig_key) {
            return Ok(None);
        }
        let cut_before = self.depth_cut;
        let res = self.walk_inner(prop, depth, budget);
        self.active.remove(&orig_key);
        if let Ok(val) = res {
            if self.depth_cut == cut_before && self.steps < MAX_SCHEMA_TYPE_STEPS {
                self.memo.insert(orig_key, val);
            }
        }
        res
    }

    fn walk_inner(&mut self, prop: &'a Value, depth: usize, budget: &mut WorkBudget) -> ToolResult<Option<TypeSet>> {
        let mut node = prop;
        if let Some(r) = self.root {
            if node.as_dict().is_some_and(|d| d.contains_key("$ref")) {
                node = resolve(node, r, 0, budget)?;
                let resolved_key = node as *const Value as usize;
                if let Some(&cached) = self.memo.get(&resolved_key) {
                    return Ok(cached);
                }
                if !self.active.insert(resolved_key) {
                    return Ok(None);
                }
                let cut_before = self.depth_cut;
                let res = self.walk_resolved(node, depth, budget);
                self.active.remove(&resolved_key);
                if let Ok(val) = res {
                    if self.depth_cut == cut_before && self.steps < MAX_SCHEMA_TYPE_STEPS {
                        self.memo.insert(resolved_key, val);
                    }
                }
                return res;
            }
        }
        self.walk_resolved(node, depth, budget)
    }

    fn walk_resolved(&mut self, node: &'a Value, depth: usize, budget: &mut WorkBudget) -> ToolResult<Option<TypeSet>> {
        let Some(p) = node.as_dict() else {
            return Ok(None);
        };
        if let Some(kind) = p.get("type") {
            if let Some(name) = kind.as_str() {
                return Ok(Some(TypeSet::of(name).unwrap_or_default()));
            }
            if let Some(items) = kind.as_list().filter(|l| !l.is_empty()) {
                if items.iter().all(|k| matches!(k, Value::Str(_))) {
                    let mut set = TypeSet::default();
                    for k in items {
                        if let Some(t) = k.as_str().and_then(TypeSet::of) {
                            set = set.union(t);
                        }
                    }
                    return Ok(Some(set));
                }
            }
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(Value::List(members)) = p.get(key) {
                if !members.is_empty() {
                    let mut set = TypeSet::default();
                    for m in members {
                        let Some(sub) = self.walk(m, depth + 1, budget)? else {
                            return Ok(None);
                        };
                        set = set.union(sub);
                    }
                    return Ok(Some(set));
                }
            }
        }
        if let Some(Value::List(items)) = p.get("enum") {
            if !items.is_empty() {
                let mut set = TypeSet::default();
                for item in items {
                    set = set.union(type_of_value(item));
                }
                return Ok(Some(set));
            }
        }
        if let Some(c) = p.get("const") {
            return Ok(Some(type_of_value(c)));
        }
        if p.contains_key("properties") {
            return Ok(Some(TypeSet::of("object").expect("valid JSON type name")));
        }
        Ok(None)
    }
}

/// JSON types allowed by a parameter schema property, resolving `$ref` against `root` with DAG memoization and `budget`.
fn schema_types_with_root_budget(
    prop: Option<&Value>,
    root: Option<&Value>,
    budget: &mut WorkBudget,
) -> ToolResult<Option<TypeSet>> {
    let Some(node) = prop else {
        return Ok(None);
    };
    SchemaTypeWalker::new(root).walk(node, 0, budget)
}

/// JSON types allowed by a parameter schema property, resolving `$ref` against `root` when provided.
fn schema_types_with_root(prop: Option<&Value>, root: Option<&Value>) -> Option<TypeSet> {
    let mut budget = WorkBudget::new();
    schema_types_with_root_budget(prop, root, &mut budget).ok().flatten()
}

/// JSON types allowed by a parameter schema property, or `None` when the schema is silent.
pub fn schema_types(prop: Option<&Value>) -> Option<TypeSet> {
    schema_types_with_root(prop, None)
}

fn fits_types(v: &Value, allowed: TypeSet) -> bool {
    let actual = type_of_value(v);
    (allowed.has("string") && actual.has("string"))
        || (allowed.has("integer") && actual.has("integer"))
        || (allowed.has("number") && (actual.has("number") || actual.has("integer")))
        || (allowed.has("boolean") && actual.has("boolean"))
        || (allowed.has("array") && actual.has("array"))
        || (allowed.has("object") && actual.has("object"))
        || (allowed.has("null") && actual.has("null"))
}

/// Close unclosed trailing JSON `[` / `{` brackets when `text` only stops short, or `None`.
pub fn closed_json(text: &str) -> Option<String> {
    let mut closers = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for b in text.bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else {
                escaped = b == b'\\';
                in_string = b != b'"';
            }
        } else if b == b'"' {
            in_string = true;
        } else if b == b'[' {
            closers.push(']');
        } else if b == b'{' {
            closers.push('}');
        } else if (b == b']' || b == b'}') && closers.pop() != Some(b as char) {
            return None;
        }
    }
    if closers.is_empty() || in_string {
        return None;
    }
    let mut out = pystr::rstrip(text).to_string();
    for ch in closers.into_iter().rev() {
        out.push(ch);
    }
    Some(out)
}

fn dsml_json_options() -> LoadOptions {
    LoadOptions { duplicates: Duplicates::LastWins, finite_only: true, replace_surrogates: true }
}

fn load_json_report(text: &str, opts: LoadOptions) -> Option<(Value, bool)> {
    pyjson::loads_report(text, opts).ok()
}

fn float_to_integral(f: f64) -> Option<Value> {
    if !f.is_finite() || f.fract() != 0.0 || f.abs() >= 1.7e38 {
        return None;
    }
    let n = f as i128;
    if let Ok(i) = i64::try_from(n) {
        Some(Value::Int(i))
    } else {
        Some(Value::Big(n.to_string()))
    }
}

/// Coerce an already-parsed JSON value toward `types` (integral float -> integer, double-encoded string -> JSON).
fn coerce_parsed_to_types(val: Value, tainted: bool, types: TypeSet, opts: LoadOptions) -> (Value, bool) {
    if let Value::Float(f) = val {
        if types.has("integer") && !types.has("number") {
            if let Some(int_v) = float_to_integral(f) {
                return (int_v, tainted);
            }
        }
    }
    if fits_types(&val, types) {
        return (val, tainted);
    }
    if let Value::Str(ref inner) = val {
        if !types.has("string") {
            if let Some((mut unwrapped, inner_tainted)) = load_json_report(pystr::strip(inner), opts) {
                if let Value::Float(f) = unwrapped {
                    if types.has("integer") && !types.has("number") {
                        if let Some(int_v) = float_to_integral(f) {
                            unwrapped = int_v;
                        }
                    }
                }
                if fits_types(&unwrapped, types) {
                    return (unwrapped, tainted || inner_tainted);
                }
            }
        }
    }
    (val, tainted)
}

fn typed_value_with_types(raw: &str, allowed: Option<TypeSet>, opts: LoadOptions) -> (Value, bool) {
    let Some(types) = allowed else {
        return load_json_report(raw, opts).unwrap_or_else(|| (Value::str(raw), false));
    };
    if types.has("string") {
        if types.has("null") && pystr::strip(raw) == "null" {
            return (Value::Null, false);
        }
        return (Value::str(raw), false);
    }
    let text = pystr::strip(raw);
    let mut candidates: Vec<(Value, bool)> = Vec::new();
    if let Some(v) = load_json_report(text, opts) {
        candidates.push(v);
    }
    if types.has("array") || types.has("object") {
        if let Some(fixed) = closed_json(text) {
            if let Some(v) = load_json_report(&fixed, opts) {
                candidates.push(v);
            }
        }
    }
    if let Some((Value::Str(inner), t0)) = candidates.first().cloned() {
        if let Some((v, t1)) = load_json_report(pystr::strip(&inner), opts) {
            candidates.push((v, t0 || t1));
        }
    }
    match text {
        "True" => candidates.push((Value::Bool(true), false)),
        "False" => candidates.push((Value::Bool(false), false)),
        "None" => candidates.push((Value::Null, false)),
        _ => {}
    }
    for (mut v, tainted) in candidates {
        if let Value::Float(f) = v {
            if types.has("integer") && !types.has("number") {
                if let Some(int_v) = float_to_integral(f) {
                    v = int_v;
                }
            }
        }
        if fits_types(&v, types) {
            return (v, tainted);
        }
    }
    (Value::str(raw), false)
}

fn param_value_with_types(raw: &str, is_string: bool, allowed: Option<TypeSet>, opts: LoadOptions) -> (Value, bool) {
    if is_string {
        if allowed.is_none_or(|t| t.has("string")) {
            return (Value::str(raw), false);
        }
        return typed_value_with_types(raw, allowed, opts);
    }
    if let Some((v, tainted)) = load_json_report(raw, opts) {
        return match allowed {
            Some(types) => coerce_parsed_to_types(v, tainted, types, opts),
            None => (v, tainted),
        };
    }
    if let Some(fixed) = closed_json(pystr::strip(raw)) {
        if let Some((v, tainted)) = load_json_report(&fixed, opts) {
            return match allowed {
                Some(types) => coerce_parsed_to_types(v, tainted, types, opts),
                None => (v, tainted),
            };
        }
    }
    if allowed.is_some() { typed_value_with_types(raw, allowed, opts) } else { (Value::str(raw), false) }
}

fn all_floats_finite(v: &Value) -> bool {
    let mut stack = vec![v];
    while let Some(cur) = stack.pop() {
        match cur {
            Value::Float(f) if !f.is_finite() => return false,
            Value::List(items) => stack.extend(items.iter()),
            Value::Dict(map) => stack.extend(map.values()),
            _ => {}
        }
    }
    true
}

fn lenient_param_value(raw: &str, is_string: bool, prop: Option<&Value>, root: Option<&Value>) -> Value {
    let allowed = schema_types_with_root(prop, root);
    let (val, tainted) = param_value_with_types(raw, is_string, allowed, dsml_json_options());
    if !all_floats_finite(&val) || json_value(&val, tainted, 1).is_err() {
        Value::str(raw)
    } else {
        val
    }
}

/// Coerce a raw parameter text according to its schema property.
pub fn typed_value(raw: &str, prop: Option<&Value>) -> Value {
    let (val, tainted) = typed_value_with_types(raw, schema_types(prop), dsml_json_options());
    if !all_floats_finite(&val) || json_value(&val, tainted, 1).is_err() { Value::str(raw) } else { val }
}

/// Coerce a DSML parameter from its raw text, `string="true|false"` attribute, and optional schema property.
pub fn param_value(raw: &str, is_string: bool, prop: Option<&Value>) -> Value {
    lenient_param_value(raw, is_string, prop, None)
}

pub(crate) fn write_arg_fragment(out: &mut String, first: bool, key: &str, value: &Value) -> Result<(), String> {
    let compact = pyjson::dumps_with(value, &DumpOptions::compact()).map_err(|e| e.to_string())?;
    out.push(if first { '{' } else { ',' });
    pyjson::write_string(out, key, false);
    out.push(':');
    out.push_str(&compact);
    Ok(())
}

// ---- Tool catalog & name resolution (exact, case-insensitive, :: suffix) ----

#[derive(Clone, Debug, Default)]
pub struct DsmlTools {
    names: Vec<String>,
    props: Vec<Option<Value>>,
    roots: Vec<Option<Value>>,
    /// When true (default), invokes of unadvertised tools still emit calls; when false, they are skipped.
    pub unknown_calls: bool,
}

impl DsmlTools {
    fn extract_props(params: Option<&Value>) -> Option<Value> {
        let root = params?;
        let resolved = resolve(root, root, 0, &mut WorkBudget::new()).ok().unwrap_or(root);
        resolved.as_dict()?.get("properties").filter(|p| p.truthy()).cloned()
    }

    pub fn from_tools(tools: &[Value]) -> Self {
        let mut names: Vec<String> = Vec::new();
        let mut props: Vec<Option<Value>> = Vec::new();
        let mut roots: Vec<Option<Value>> = Vec::new();
        for t in tools {
            let Some(td) = t.as_dict() else { continue };
            let f = match td.get("function") {
                Some(Value::Dict(inner)) => inner,
                _ => td,
            };
            if f.get("name").is_none_or(|v| !v.truthy()) {
                continue;
            }
            let ns = td.get("namespace").filter(|v| !v.is_null()).or_else(|| f.get("namespace"));
            let Some(name) = crate::deepseekv41::qualified_name(f, ns) else { continue };
            let root = f.get("parameters").cloned();
            let properties = Self::extract_props(root.as_ref());
            if let Some(pos) = names.iter().position(|seen| seen == &name) {
                props[pos] = properties;
                roots[pos] = root;
            } else {
                names.push(name);
                props.push(properties);
                roots.push(root);
            }
        }
        DsmlTools { names, props, roots, unknown_calls: true }
    }

    pub fn from_definitions(definitions: &Definitions) -> Self {
        let mut names = Vec::with_capacity(definitions.len());
        let mut props = Vec::with_capacity(definitions.len());
        let mut roots = Vec::with_capacity(definitions.len());
        for (name, def) in definitions {
            let root = def.get("parameters").cloned();
            let properties = Self::extract_props(root.as_ref());
            names.push(name.clone());
            props.push(properties);
            roots.push(root);
        }
        DsmlTools { names, props, roots, unknown_calls: true }
    }

    pub fn offered(&self) -> bool {
        !self.names.is_empty()
    }

    /// Index of the offered tool matching `name` (exact, else last case-insensitive, else last `::` suffix).
    pub fn known(&self, name: &str) -> Option<usize> {
        if let Some(i) = self.names.iter().position(|n| n == name) {
            return Some(i);
        }
        let mut found = None;
        for (i, n) in self.names.iter().enumerate() {
            if n.eq_ignore_ascii_case(name) {
                found = Some(i);
            }
        }
        if found.is_some() {
            return found;
        }
        let tail = name.rsplit_once("::").map_or(name, |(_, t)| t);
        for (i, n) in self.names.iter().enumerate() {
            if n.eq_ignore_ascii_case(tail) {
                found = Some(i);
            }
        }
        found
    }

    pub fn resolve<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        if let Some(i) = self.known(name) {
            return Some(self.names[i].as_str());
        }
        if self.unknown_calls && !name.is_empty() { Some(name) } else { None }
    }

    pub fn prop(&self, call_name: &str, key: &str) -> Option<&Value> {
        let i = self.known(call_name)?;
        self.props[i].as_ref()?.as_dict()?.get(key)
    }

    pub fn prop_with_root(&self, call_name: &str, key: &str) -> (Option<&Value>, Option<&Value>) {
        let Some(i) = self.known(call_name) else {
            return (None, None);
        };
        let prop = self.props[i].as_ref().and_then(Value::as_dict).and_then(|d| d.get(key));
        (prop, self.roots[i].as_ref())
    }
}

/// Resolve an invoke name against `Definitions` (exact, case-insensitive, or `::` suffix).
pub(crate) fn resolve_definition_name<'a>(definitions: &'a Definitions, name: &'a str) -> Option<&'a str> {
    if let Some((k, _)) = definitions.get_key_value(name) {
        return Some(k.as_str());
    }
    let mut found = None;
    for k in definitions.keys() {
        if k.eq_ignore_ascii_case(name) {
            found = Some(k.as_str());
        }
    }
    if found.is_some() {
        return found;
    }
    let tail = name.rsplit_once("::").map_or(name, |(_, t)| t);
    for k in definitions.keys() {
        if k.eq_ignore_ascii_case(tail) {
            found = Some(k.as_str());
        }
    }
    found
}

// ---- Structural parameter-aware block event scanner ----

#[derive(Clone, Debug)]
enum BlockEvent {
    InvokeOpen(InvokeHead),
    InvokeClose(Span),
    ParamOpen(ParamHead),
    BlockClose(Span),
}

/// Probe a structural DSML tag starting at exact byte offset `p` (where `text[p..]` begins with `<`).
fn probe_structural_at(text: &str, p: usize, markers: Markers<'_>) -> Probe<BlockEvent> {
    let rest = &text[p..];
    if (rest.starts_with(MARK) && !markers.at(p + 1)) || (rest.starts_with(MARK_CLOSE) && !markers.at(p + 2)) {
        return Probe::No;
    }
    if rest.starts_with(MARK_CLOSE) {
        match invoke_end_at(text, p) {
            Probe::Ok(span) => return Probe::Ok(BlockEvent::InvokeClose(span)),
            Probe::More => return Probe::More,
            Probe::No => {}
        }
        match block_tag_at(text, p, true) {
            Probe::Ok(span) => return Probe::Ok(BlockEvent::BlockClose(span)),
            Probe::More => return Probe::More,
            Probe::No => return Probe::No,
        }
    }
    if rest.starts_with(MARK) {
        match invoke_at(text, p) {
            Probe::Ok(head) => return Probe::Ok(BlockEvent::InvokeOpen(head)),
            Probe::More => return Probe::More,
            Probe::No => {}
        }
        match param_head_at(text, p, markers.respelled) {
            Probe::Ok(head) => return Probe::Ok(BlockEvent::ParamOpen(head)),
            Probe::More => return Probe::More,
            Probe::No => return Probe::No,
        }
    }
    if MARK.starts_with(rest) || MARK_CLOSE.starts_with(rest) {
        Probe::More
    } else {
        Probe::No
    }
}

/// Scan `text[from..]` for the next structural tag outside a parameter value.
/// Returns `(Some((event, pos)), pos)` on a complete tag, or `(None, resume_at)` when waiting on a
/// partial tag at `resume_at` or at `text.len()` on EOF (preventing O(N^2) rescans).
fn next_structural_event_resume(text: &str, from: usize, markers: Markers<'_>) -> (Option<(BlockEvent, usize)>, usize) {
    let mut i = from;
    while i < text.len() {
        let Some(rel) = text[i..].find('<') else {
            return (None, text.len());
        };
        let p = i + rel;
        match probe_structural_at(text, p, markers) {
            Probe::Ok(ev) => return (Some((ev, p)), p),
            Probe::More => return (None, p),
            Probe::No => {
                let rest = &text[p..];
                if rest.starts_with(MARK_CLOSE) {
                    i = p + MARK_CLOSE.len();
                } else if rest.starts_with(MARK) {
                    i = p + MARK.len();
                } else {
                    i = p + 1;
                }
            }
        }
    }
    (None, text.len())
}

/// Scan `text[from..]` for the next structural tag outside a parameter value.
fn next_structural_event(text: &str, from: usize, markers: Markers<'_>) -> Option<(BlockEvent, usize)> {
    next_structural_event_resume(text, from, markers).0
}

// ---- Whole-reply parser & standalone incremental streaming extractor ----

#[derive(Clone, Debug, PartialEq)]
pub struct DsmlCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub closed: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DsmlReply {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<DsmlCall>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProseMode {
    Thinking,
    Content,
    // The server has already removed EOS and separated the reasoning.
    AnswerOnly,
}

enum Boundary {
    Text,
    ThinkEnd(usize),
    Calls(usize),
    Eos,
}

struct ProsePiece {
    ready: String,
    // Keep the raw separator for fallback until the parser finds a usable invoke.
    cut: usize,
    boundary: Boundary,
}

/// Recipe 0.2 discards leading newlines and all newlines before a structural marker.
/// A failed marker match must release the newlines, even if the next chunk splits the tag.
#[derive(Clone, Debug, Default)]
pub(crate) struct DsmlProse {
    started: bool,
    // The buffer starts with this many newlines. Skip them on the next scan to keep it linear.
    held_newlines: usize,
    // The stop filter can hold arbitrary prefixes. Record offsets before it buffers a token.
    controls: Option<Vec<usize>>,
    received: usize,
    consumed: usize,
    /// The opening tag of a block can hold more white space.
    spaced: bool,
}

impl DsmlProse {
    pub(crate) fn new(spaced: bool) -> Self {
        Self { spaced, ..Self::default() }
    }

    pub(crate) fn markers(&self) -> Markers<'_> {
        Markers { controls: self.controls.as_deref(), base: self.consumed, respelled: false }
    }

    /// True for a token stream: ordinary tokens that spell a marker are then not controls.
    pub(crate) fn has_controls(&self) -> bool {
        self.controls.is_some()
    }

    /// The number of newlines at the start of the pending text that a scan already read.
    pub(crate) fn held_newlines(&self) -> usize {
        self.held_newlines
    }

    /// The caller took count bytes (a block of calls) off the front of the pending text.
    pub(crate) fn skip(&mut self, count: usize) {
        self.consumed += count;
        self.held_newlines = 0;
        // Newlines after a block are not at the start of the answer.
        self.started = true;
    }

    pub(crate) fn record(&mut self, text: &str, token: Option<u32>, dsml_id: u32, end_id: Option<u32>) {
        let controls = self.controls.get_or_insert_default();
        // A decoder may release earlier, incomplete UTF-8 together with the control.
        let marker = if token == Some(dsml_id) {
            Some(DSML)
        } else if token.is_some() && token == end_id {
            Some(THINK_END)
        } else {
            None
        };
        if let Some(prefix) = marker.and_then(|m| text.strip_suffix(m)) {
            controls.push(self.received + prefix.len());
        }
        self.received += text.len();
    }

    fn append(&mut self, out: &mut String, piece: &str) {
        let piece = if self.started { piece } else { piece.trim_start_matches('\n') };
        out.push_str(piece);
        self.started |= !piece.is_empty();
    }

    fn split(&mut self, text: &str, mode: ProseMode, offered: bool, finished: bool) -> ProsePiece {
        let check_eos = mode != ProseMode::AnswerOnly && self.controls.is_none();
        let mut ready = String::new();
        let mut begin = 0;
        let mut end = text.len();
        let mut boundary = Boundary::Text;
        let scan = self.held_newlines;
        for (offset, _) in text[scan..].match_indices('<') {
            let at = scan + offset;
            let rest = &text[at..];
            if check_eos && rest.starts_with(EOS) {
                end = at;
                boundary = Boundary::Eos;
                break;
            }
            if rest.starts_with(THINK_END) && self.markers().at(at) {
                if mode == ProseMode::Thinking {
                    end = at;
                    boundary = Boundary::ThinkEnd(at + THINK_END.len());
                    break;
                }
                // An extra thinking end token in answer text is not content.
                self.append(&mut ready, &text[begin..at]);
                self.started = true;
                begin = at + THINK_END.len();
                continue;
            }
            let block = match offered {
                true if self.spaced => respell::opener_at(text, at),
                true => block_tag_at(text, at, false),
                false => Probe::No,
            };
            if let Probe::Ok(span) = block {
                if self.markers().at(at + 1) {
                    end = at;
                    boundary = Boundary::Calls(span.end);
                    break;
                }
            }
            if !finished
                && (THINK_END.starts_with(rest)
                    || (check_eos && EOS.starts_with(rest))
                    || (offered && (MARK.starts_with(rest) || matches!(block, Probe::More))))
            {
                end = at;
                break;
            }
        }
        let hold = match boundary {
            Boundary::Eos => false,
            Boundary::Text => !finished && (offered || mode == ProseMode::Thinking),
            Boundary::Calls(_) | Boundary::ThinkEnd(_) => true,
        };
        let cut = if hold {
            let from = begin.max(scan);
            let body = text[from..end].trim_end_matches('\n');
            if body.is_empty() {
                begin
            } else {
                from + body.len()
            }
        } else {
            end
        };
        self.append(&mut ready, &text[begin..cut]);
        self.held_newlines = if matches!(boundary, Boundary::Text) { end - cut } else { 0 };
        if matches!(boundary, Boundary::ThinkEnd(_)) {
            self.started = false;
        }
        ProsePiece { ready, cut, boundary }
    }

    /// Return the answer only when a real thinking end or calls opener ends reasoning.
    pub(crate) fn reasoning(
        &mut self,
        pending: &mut String,
        offered: bool,
        finished: bool,
    ) -> (String, Option<String>) {
        let piece = self.split(pending, ProseMode::Thinking, offered, finished);
        let cut = match piece.boundary {
            Boundary::ThinkEnd(after) => after,
            _ => piece.cut,
        };
        pending.drain(..cut);
        self.consumed += cut;
        let answer = if matches!(piece.boundary, Boundary::ThinkEnd(_) | Boundary::Calls(_)) {
            self.started = false;
            Some(std::mem::take(pending))
        } else {
            None
        };
        (piece.ready, answer)
    }

    pub(crate) fn answer(&mut self, pending: &mut String, finished: bool) -> (String, bool) {
        let piece = self.split(pending, ProseMode::AnswerOnly, true, finished);
        pending.drain(..piece.cut);
        self.consumed += piece.cut;
        (piece.ready, matches!(piece.boundary, Boundary::Calls(_)))
    }
}

/// Parse a complete DeepSeek-V4.1 assistant reply into reasoning, content, and typed DSML tool calls.
pub fn parse_dsml_reply(text: &str, thinking: bool, tools: &DsmlTools) -> DsmlReply {
    let mut rest = text.split(EOS).next().unwrap_or(text);
    let mode = if thinking { ProseMode::Thinking } else { ProseMode::Content };
    let mut prose = DsmlProse::default();
    let mut piece = prose.split(rest, mode, tools.offered(), true);
    let mut reasoning = String::new();
    if thinking {
        reasoning = std::mem::take(&mut piece.ready);
        if let Boundary::ThinkEnd(after) = piece.boundary {
            rest = &rest[after..];
            piece = prose.split(rest, ProseMode::Content, tools.offered(), true);
        }
    }
    let mut content = piece.ready;
    let mut calls = Vec::new();
    if let Boundary::Calls(after) = piece.boundary {
        for mut call in parse_invokes_lenient(rest, after, tools) {
            if let Some(resolved) = tools.resolve(&call.name) {
                call.name = resolved.to_string();
                calls.push(call);
            }
        }
        if calls.is_empty() {
            content.push_str(&rest[piece.cut..]);
        }
    }
    DsmlReply { reasoning, content, calls }
}

struct PendingInvoke {
    id: String,
    name: String,
    args: Vec<(String, Value)>,
    seen: HashSet<String>,
    closed: bool,
}

fn parse_invokes_lenient(text: &str, start: usize, tools: &DsmlTools) -> Vec<DsmlCall> {
    let mut calls = Vec::new();
    let mut pos = start;
    let mut current: Option<PendingInvoke> = None;

    let flush_current = |calls: &mut Vec<DsmlCall>, cur: Option<PendingInvoke>| {
        if let Some(inv) = cur {
            let arguments = if inv.args.is_empty() {
                "{}".to_string()
            } else {
                let mut s = String::new();
                for (i, (k, v)) in inv.args.iter().enumerate() {
                    let _ = write_arg_fragment(&mut s, i == 0, k, v);
                }
                s.push('}');
                s
            };
            calls.push(DsmlCall { id: inv.id, name: inv.name, arguments, closed: inv.closed });
        }
    };

    while let Some((event, _)) = next_structural_event(text, pos, Markers::default()) {
        match event {
            BlockEvent::BlockClose(_) => {
                flush_current(&mut calls, current.take());
                break;
            }
            BlockEvent::InvokeOpen(head) => {
                flush_current(&mut calls, current.take());
                let id = format!("call_{}", calls.len());
                pos = head.span.end;
                current = Some(PendingInvoke {
                    id,
                    name: head.name,
                    args: Vec::new(),
                    seen: HashSet::new(),
                    closed: false,
                });
            }
            BlockEvent::InvokeClose(span) => {
                if let Some(cur) = current.as_mut() {
                    cur.closed = true;
                }
                flush_current(&mut calls, current.take());
                pos = span.end;
            }
            BlockEvent::ParamOpen(head) => {
                let Some(close) = param_close(text, head.end) else {
                    // Unterminated parameter at EOF.
                    break;
                };
                if let Some(cur) = current.as_mut() {
                    if cur.seen.insert(head.name.clone()) {
                        let raw = &text[head.end..close.start];
                        let (prop, root) = tools.prop_with_root(&cur.name, &head.name);
                        let val = lenient_param_value(raw, head.is_string, prop, root);
                        cur.args.push((head.name, val));
                    }
                }
                pos = close.end;
            }
        }
    }
    flush_current(&mut calls, current.take());
    calls
}

/// Incremental deltas produced by one `feed` / `feed_bytes` call on [`DeepseekV41StreamParser`].
#[derive(Clone, Debug, Default)]
pub struct DeepseekV41Delta {
    pub reasoning_content: String,
    pub content: String,
    /// OpenAI streaming delta objects: `{"tool_calls": [{"index": i, ...}]}`.
    pub tool_calls: Vec<Value>,
}

/// Final accumulated result returned by [`DeepseekV41StreamParser::finish`].
#[derive(Clone, Debug)]
pub struct DeepseekV41Finished {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<Value>,
    pub tail_reasoning_content: String,
    pub tail_content: String,
    pub tail_tool_calls: Vec<Value>,
    pub finish_reason: String,
}

#[derive(Clone, Debug)]
struct ActiveInvoke {
    name: String,
    resolved: Option<String>,
    call_index: Option<usize>,
    seen: HashSet<String>,
    arg_count: usize,
    args_text: String,
    closed: bool,
    pending_param: Option<ParamHead>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamPhase {
    Thinking,
    Content,
    InCalls,
    /// Block closed with 0 usable calls: remaining text until EOS is emitted verbatim as content.
    PostFallbackContent,
    /// Block closed after usable calls: keep watching only for trailing EOS so `stopped()` stays split-invariant.
    AfterCalls,
    Done,
}

/// Chunk-split-invariant streaming parser for DeepSeek-V4.1 replies (thinking + content + spaced DSML tool calls).
///
/// Supports arbitrary UTF-8 string splits via [`feed`](Self::feed) as well as raw byte splits inside
/// multi-byte UTF-8 characters (including 3-byte `｜` `U+FF5C`) via [`feed_bytes`](Self::feed_bytes).
/// [`finish`](Self::finish) is idempotent.
#[derive(Clone, Debug)]
pub struct DeepseekV41StreamParser {
    tools: DsmlTools,
    tool_choice_none: bool,
    phase: StreamPhase,
    eos_seen: bool,
    finish_reason: Option<String>,
    utf8_buf: Vec<u8>,
    buf: String,
    prose: DsmlProse,
    /// Opening separator + `<｜DSML｜ calls>` tag kept until at least one usable call is emitted,
    /// enabling lossless content fallback if the block yields zero usable calls.
    block_prefix: String,
    scan_pos: usize,
    eos_scan_from: usize,
    param_close_scan: usize,
    reasoning_content: String,
    content: String,
    active: Option<ActiveInvoke>,
    skip_param_from: Option<usize>,
    calls: Vec<(String, String, String)>,
}

impl DeepseekV41StreamParser {
    pub fn new(thinking: bool, tools: DsmlTools) -> Self {
        DeepseekV41StreamParser {
            tools,
            tool_choice_none: false,
            phase: if thinking { StreamPhase::Thinking } else { StreamPhase::Content },
            eos_seen: false,
            finish_reason: None,
            utf8_buf: Vec::new(),
            buf: String::new(),
            prose: DsmlProse::default(),
            block_prefix: String::new(),
            scan_pos: 0,
            eos_scan_from: 0,
            param_close_scan: 0,
            reasoning_content: String::new(),
            content: String::new(),
            active: None,
            skip_param_from: None,
            calls: Vec::new(),
        }
    }

    /// Disable tool-call extraction (e.g. `tool_choice: "none"`), routing any DSML markup to content.
    pub fn with_tool_choice_none(mut self, none: bool) -> Self {
        self.tool_choice_none = none;
        self
    }

    pub fn stopped(&self) -> bool {
        self.eos_seen
    }

    fn tools_enabled(&self) -> bool {
        !self.tool_choice_none && self.tools.offered()
    }

    /// Feed raw UTF-8 bytes, holding incomplete multi-byte sequences (such as split `｜` `U+FF5C`)
    /// until the character completes.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> DeepseekV41Delta {
        if self.phase == StreamPhase::Done || bytes.is_empty() {
            return DeepseekV41Delta::default();
        }
        self.utf8_buf.extend_from_slice(bytes);
        let ready = drain_utf8_prefix(&mut self.utf8_buf);
        if ready.is_empty() {
            DeepseekV41Delta::default()
        } else {
            self.feed(&ready)
        }
    }

    /// Feed a UTF-8 text chunk and return incremental deltas.
    pub fn feed(&mut self, text: &str) -> DeepseekV41Delta {
        let mut delta = DeepseekV41Delta::default();
        if self.phase == StreamPhase::Done || text.is_empty() {
            return delta;
        }
        self.buf.push_str(text);
        self.pump(&mut delta, false);
        delta
    }

    /// Finalize the stream at EOF, flushing any held bytes/text and closing open calls.
    /// Idempotent: subsequent calls return the cached result with empty `tail_*` fields.
    pub fn finish(&mut self, upstream_reason: &str) -> DeepseekV41Finished {
        let mut delta = DeepseekV41Delta::default();
        if self.finish_reason.is_none() {
            if !self.utf8_buf.is_empty() {
                self.utf8_buf.clear();
                self.buf.push('\u{fffd}');
            }
            self.pump(&mut delta, true);
            if let Some(inv) = self.active.take() {
                self.close_active_invoke(inv, &mut delta);
            }
            self.buf.clear();
            self.block_prefix.clear();
            self.phase = StreamPhase::Done;
            let reason = if !self.calls.is_empty() && matches!(upstream_reason, "stop" | "eos" | "") {
                "tool_calls".to_string()
            } else if upstream_reason.is_empty() || upstream_reason == "eos" {
                "stop".to_string()
            } else {
                upstream_reason.to_string()
            };
            self.finish_reason = Some(reason);
        }
        let tool_calls = self
            .calls
            .iter()
            .map(|(id, name, args)| {
                let mut func = Dict::new();
                func.insert("name".into(), Value::Str(name.clone()));
                func.insert("arguments".into(), Value::Str(args.clone()));
                let mut entry = Dict::new();
                entry.insert("id".into(), Value::Str(id.clone()));
                entry.insert("type".into(), Value::str("function"));
                entry.insert("function".into(), Value::Dict(func));
                Value::Dict(entry)
            })
            .collect();
        DeepseekV41Finished {
            reasoning_content: self.reasoning_content.clone(),
            content: self.content.clone(),
            tool_calls,
            tail_reasoning_content: delta.reasoning_content,
            tail_content: delta.content,
            tail_tool_calls: delta.tool_calls,
            finish_reason: self.finish_reason.clone().unwrap_or_else(|| "stop".into()),
        }
    }

    fn pump(&mut self, delta: &mut DeepseekV41Delta, finished: bool) {
        let offered = self.tools_enabled();
        loop {
            match self.phase {
                StreamPhase::Done => return,
                StreamPhase::Thinking | StreamPhase::Content => {
                    let thinking = self.phase == StreamPhase::Thinking;
                    let mode = if thinking { ProseMode::Thinking } else { ProseMode::Content };
                    let piece = self.prose.split(&self.buf, mode, offered, finished);
                    if thinking {
                        self.reasoning_content.push_str(&piece.ready);
                        delta.reasoning_content.push_str(&piece.ready);
                    } else {
                        self.content.push_str(&piece.ready);
                        delta.content.push_str(&piece.ready);
                    }
                    match piece.boundary {
                        Boundary::Text => {
                            self.buf.drain(..piece.cut);
                            return;
                        }
                        Boundary::Eos => {
                            self.buf.clear();
                            self.eos_seen = true;
                            self.phase = StreamPhase::Done;
                            return;
                        }
                        Boundary::ThinkEnd(after) => {
                            self.buf.drain(..after);
                            self.phase = StreamPhase::Content;
                        }
                        Boundary::Calls(after) => {
                            self.block_prefix = self.buf[piece.cut..after].to_string();
                            self.buf.drain(..after);
                            self.phase = StreamPhase::InCalls;
                        }
                    }
                }
                StreamPhase::InCalls => {
                    if !self.eos_seen {
                        let start = floor_char_boundary(&self.buf, self.eos_scan_from.saturating_sub(EOS.len()));
                        if let Some(rel) = self.buf[start..].find(EOS) {
                            self.buf.truncate(start + rel);
                            self.eos_seen = true;
                        }
                        self.eos_scan_from = self.buf.len();
                    }
                    let phase_changed = self.pump_calls(delta);
                    if phase_changed {
                        continue;
                    }
                    if self.eos_seen || finished {
                        if let Some(inv) = self.active.take() {
                            self.close_active_invoke(inv, delta);
                        }
                        if self.calls.is_empty() {
                            if !self.block_prefix.is_empty() {
                                self.content.push_str(&self.block_prefix);
                                delta.content.push_str(&self.block_prefix);
                                self.block_prefix.clear();
                            }
                            if !self.buf.is_empty() {
                                self.content.push_str(&self.buf);
                                delta.content.push_str(&self.buf);
                            }
                        }
                        self.buf.clear();
                        self.block_prefix.clear();
                        self.phase = StreamPhase::Done;
                    }
                    return;
                }
                StreamPhase::PostFallbackContent => {
                    if self.eos_seen {
                        if !self.buf.is_empty() {
                            self.content.push_str(&self.buf);
                            delta.content.push_str(&self.buf);
                            self.buf.clear();
                        }
                        self.phase = StreamPhase::Done;
                        return;
                    }
                    if let Some(ep) = self.buf.find(EOS) {
                        if ep > 0 {
                            let piece = self.buf[..ep].to_string();
                            self.content.push_str(&piece);
                            delta.content.push_str(&piece);
                        }
                        self.buf.clear();
                        self.eos_seen = true;
                        self.phase = StreamPhase::Done;
                        return;
                    }
                    let hold = if finished { 0 } else { partial_suffix(&self.buf, EOS) };
                    let emit = self.buf.len() - hold;
                    if emit > 0 {
                        let piece = self.buf[..emit].to_string();
                        self.content.push_str(&piece);
                        delta.content.push_str(&piece);
                        self.buf.drain(..emit);
                    }
                    if finished {
                        self.phase = StreamPhase::Done;
                    }
                    return;
                }
                StreamPhase::AfterCalls => {
                    if self.eos_seen || finished {
                        self.buf.clear();
                        self.phase = StreamPhase::Done;
                        return;
                    }
                    if self.buf.contains(EOS) {
                        self.eos_seen = true;
                        self.buf.clear();
                        self.phase = StreamPhase::Done;
                        return;
                    }
                    let keep = partial_suffix(&self.buf, EOS);
                    let drop = self.buf.len() - keep;
                    if drop > 0 {
                        self.buf.drain(..drop);
                    }
                    return;
                }
            }
        }
    }

    /// Returns `true` when `self.phase` transitioned out of `InCalls` so `pump` should continue immediately.
    fn pump_calls(&mut self, delta: &mut DeepseekV41Delta) -> bool {
        loop {
            if let Some(from) = self.skip_param_from {
                let search_from = self.param_close_scan.max(from);
                let Some(close) = param_close(&self.buf, search_from) else {
                    self.param_close_scan =
                        floor_char_boundary(&self.buf, self.buf.len().saturating_sub(PARAM_CLOSE_LOOKBACK)).max(from);
                    return false;
                };
                self.skip_param_from = None;
                self.param_close_scan = close.end;
                self.scan_pos = close.end;
                continue;
            }
            if let Some(ref mut inv) = self.active {
                if let Some(param) = inv.pending_param.clone() {
                    let search_from = self.param_close_scan.max(param.end);
                    let Some(close) = param_close(&self.buf, search_from) else {
                        self.param_close_scan =
                            floor_char_boundary(&self.buf, self.buf.len().saturating_sub(PARAM_CLOSE_LOOKBACK))
                                .max(param.end);
                        return false;
                    };
                    let raw = &self.buf[param.end..close.start];
                    if inv.seen.insert(param.name.clone()) {
                        let lookup_name = inv.resolved.as_deref().unwrap_or(&inv.name);
                        let (prop, root) = self.tools.prop_with_root(lookup_name, &param.name);
                        let val = lenient_param_value(raw, param.is_string, prop, root);
                        let mut frag = String::new();
                        if write_arg_fragment(&mut frag, inv.arg_count == 0, &param.name, &val).is_ok() {
                            inv.arg_count += 1;
                            inv.args_text.push_str(&frag);
                            if let Some(idx) = inv.call_index {
                                self.calls[idx].2.push_str(&frag);
                                push_args_delta(&mut delta.tool_calls, idx, &frag);
                            }
                        }
                    }
                    inv.pending_param = None;
                    self.param_close_scan = close.end;
                    self.scan_pos = close.end;
                    continue;
                }
            }

            let (ev, resume_at) = next_structural_event_resume(&self.buf, self.scan_pos, Markers::default());
            let Some((event, _)) = ev else {
                self.scan_pos = resume_at;
                return false;
            };
            match event {
                BlockEvent::BlockClose(span) => {
                    if let Some(inv) = self.active.take() {
                        self.close_active_invoke(inv, delta);
                    }
                    if self.calls.is_empty() {
                        // Zero usable calls: emit full raw block verbatim and continue emitting trailing text.
                        if !self.block_prefix.is_empty() {
                            self.content.push_str(&self.block_prefix);
                            delta.content.push_str(&self.block_prefix);
                            self.block_prefix.clear();
                        }
                        let block_body = self.buf[..span.end].to_string();
                        self.content.push_str(&block_body);
                        delta.content.push_str(&block_body);
                        self.buf.drain(..span.end);
                        self.scan_pos = 0;
                        self.eos_scan_from = 0;
                        self.param_close_scan = 0;
                        self.skip_param_from = None;
                        self.phase = StreamPhase::PostFallbackContent;
                    } else {
                        self.block_prefix.clear();
                        self.buf.drain(..span.end);
                        self.scan_pos = 0;
                        self.eos_scan_from = 0;
                        self.param_close_scan = 0;
                        self.phase = StreamPhase::AfterCalls;
                    }
                    return true;
                }
                BlockEvent::InvokeOpen(head) => {
                    if let Some(prev) = self.active.take() {
                        self.close_active_invoke(prev, delta);
                    }
                    let resolved = self.tools.resolve(&head.name).map(str::to_string);
                    let call_index = resolved.as_ref().map(|rname| {
                        self.block_prefix.clear();
                        let idx = self.calls.len();
                        let id = new_call_id();
                        self.calls.push((id.clone(), rname.clone(), String::new()));
                        push_open_delta(&mut delta.tool_calls, idx, &id, rname);
                        idx
                    });
                    self.scan_pos = head.span.end;
                    self.active = Some(ActiveInvoke {
                        name: head.name,
                        resolved,
                        call_index,
                        seen: HashSet::new(),
                        arg_count: 0,
                        args_text: String::new(),
                        closed: false,
                        pending_param: None,
                    });
                }
                BlockEvent::InvokeClose(span) => {
                    if let Some(mut inv) = self.active.take() {
                        inv.closed = true;
                        self.close_active_invoke(inv, delta);
                    }
                    self.scan_pos = span.end;
                }
                BlockEvent::ParamOpen(head) => {
                    self.scan_pos = head.end;
                    self.param_close_scan = head.end;
                    if let Some(inv) = self.active.as_mut() {
                        inv.pending_param = Some(head);
                    } else {
                        self.skip_param_from = Some(head.end);
                    }
                }
            }
        }
    }

    fn close_active_invoke(&mut self, inv: ActiveInvoke, delta: &mut DeepseekV41Delta) {
        if let Some(idx) = inv.call_index {
            let tail = if inv.arg_count == 0 { "{}" } else { "}" };
            self.calls[idx].2.push_str(tail);
            push_args_delta(&mut delta.tool_calls, idx, tail);
        }
    }
}

fn drain_utf8_prefix(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                out.push_str(s);
                buf.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(std::str::from_utf8(&buf[..valid]).expect("validated UTF-8 prefix"));
                    buf.drain(..valid);
                }
                match e.error_len() {
                    Some(bad) => {
                        out.push('\u{fffd}');
                        buf.drain(..bad);
                    }
                    None => break,
                }
            }
        }
    }
    out
}

fn push_open_delta(out: &mut Vec<Value>, index: usize, id: &str, name: &str) {
    let mut func = Dict::new();
    func.insert("name".into(), Value::str(name));
    func.insert("arguments".into(), Value::str(""));
    let mut item = Dict::new();
    item.insert("index".into(), Value::Int(index as i64));
    item.insert("id".into(), Value::str(id));
    item.insert("type".into(), Value::str("function"));
    item.insert("function".into(), Value::Dict(func));
    out.push(tool_calls_delta(item));
}

fn push_args_delta(out: &mut Vec<Value>, index: usize, piece: &str) {
    if piece.is_empty() {
        return;
    }
    let mut func = Dict::new();
    func.insert("arguments".into(), Value::str(piece));
    let mut item = Dict::new();
    item.insert("index".into(), Value::Int(index as i64));
    item.insert("function".into(), Value::Dict(func));
    out.push(tool_calls_delta(item));
}

// ---- ToolOutput / ToolCallStream (`Flavor::DeepseekV41`) integration ----

/// True if `raw` contains a DSML block close (`</｜DSML｜ calls>`) immediately followed
/// (allowing only optional whitespace) by a new block open (`<｜DSML｜ calls>`),
/// indicating a cut parameter whose closing tag is missing.
fn param_crosses_block_boundary(raw: &str, markers: Markers<'_>) -> bool {
    block_boundary(raw, markers).is_some()
}

/// The index after that block close.
fn block_boundary(raw: &str, markers: Markers<'_>) -> Option<usize> {
    let mut pos = 0;
    while let Some(close) = block_tag(raw, pos, raw.len(), true) {
        let rest = pystr::lstrip(&raw[close.end..]);
        if markers.at(close.start + 2)
            && markers.at(raw.len() - rest.len() + 1)
            && mark_at(rest, 0, false).and_then(|n| spaced_word(rest, n, &BLOCK_OPEN_TAILS)).is_some()
        {
            return Some(close.end);
        }
        pos = close.end;
    }
    None
}

/// A damaged parameter end tag that runs into the tag of the next parameter, in each spelling that respell.rs reads.
static DAMAGED_CLOSE: LazyLock<Regex> = LazyLock::new(|| {
    let string = r#"(?:string\s*=\s*["']?(?:true|false)["']?\s+)?"#;
    let tag = r"</｜DSML｜[\sa-z]*<?｜?[A-Z]*｜?\s*[a-z]*";
    Regex::new(&format!(r#"{tag}\s+{string}name\s*=\s*["']([^"']*)["']"#)).expect("a valid pattern")
});

/// True if a value took its end tag from a later parameter: it holds an invoke tag and its first parameter tag, a line
/// that starts with the tag of an advertised parameter, a damaged end tag before such a tag, or such a tag in a line for
/// a parameter that is not given yet. Other tags in a value are data.
fn value_holds_parameter(raw: &str, markers: Markers<'_>, properties: &Value, given: impl Fn(&str) -> bool) -> bool {
    let damaged = DAMAGED_CLOSE.captures_iter(raw).any(|tag| {
        let at = tag.get(0).expect("the match").start();
        markers.at(at + 2) && properties.get(&tag[1]).is_some()
    });
    let spaced = |(at, _): (usize, &str)| markers.at(at + 2) && respell::runs_into_tag(raw, at);
    let opens = |(at, _): (usize, &str)| match respell::tag_at(raw, at) {
        _ if !markers.at(at + 1) => false,
        Probe::Ok((respell::Tag::Invoke(_), end)) => {
            let next = raw.len() - pystr::lstrip(&raw[end..]).len();
            next < raw.len() && markers.at(next + 1) && matches!(respell::param_at(raw, next), Probe::Ok(_))
        }
        Probe::Ok((respell::Tag::Param(head), _)) => {
            let line = raw[..at].trim_end_matches([' ', '\t']);
            (line.is_empty() || line.ends_with('\n') || !given(&head.name)) && properties.get(&head.name).is_some()
        }
        _ => false,
    };
    damaged || raw.match_indices(MARK_CLOSE).any(spaced) || raw.match_indices(MARK).any(opens)
}

/// How far a DSML calls block goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Extent {
    Open,
    /// The index after the closing block tag.
    Closed(usize),
    /// A cut parameter runs into the next block. The index after the block close in its value.
    Crossed(usize),
    /// Text that is no tag stands between the tags, from this index.
    Text(usize),
}

/// The extent of the block at the start of `calls_text` (optional newlines, then `<｜DSML｜ calls>`).
/// tags_only: text between the tags ends the scan.
pub(crate) fn block_extent(calls_text: &str, markers: Markers<'_>, tags_only: bool) -> Extent {
    let Some(open) = block_tag(calls_text, 0, calls_text.len(), false) else {
        return Extent::Open;
    };
    let mut pos = open.end;
    loop {
        let event = if tags_only {
            let rest_start = calls_text.len() - pystr::lstrip(&calls_text[pos..]).len();
            if rest_start == calls_text.len() {
                return Extent::Open;
            }
            match probe_structural_at(calls_text, rest_start, markers) {
                Probe::Ok(ev) => ev,
                Probe::More => return Extent::Open,
                Probe::No => return Extent::Text(rest_start),
            }
        } else {
            let (event, _) = next_structural_event_resume(calls_text, pos, markers);
            let Some((event, _)) = event else { return Extent::Open };
            event
        };
        match event {
            BlockEvent::BlockClose(s) => return Extent::Closed(s.end),
            BlockEvent::InvokeOpen(h) => pos = h.span.end,
            BlockEvent::InvokeClose(s) => pos = s.end,
            BlockEvent::ParamOpen(h) => {
                let close = marked_param_close(calls_text, h.end, markers);
                let raw = &calls_text[h.end..close.map_or(calls_text.len(), |c| c.start)];
                if let Some(end) = block_boundary(raw, markers.after(h.end)) {
                    return Extent::Crossed(h.end + end);
                }
                let Some(close) = close else { return Extent::Open };
                pos = close.end;
            }
        }
    }
}

fn next_boundary(text: &str, mut pos: usize) -> Option<(usize, usize, usize)> {
    while let Some(close) = block_tag(text, pos, text.len(), true) {
        let rest = pystr::lstrip(&text[close.end..]);
        let open_start = text.len() - rest.len();
        if let Some(after_mark) = mark_at(rest, 0, false) {
            if let Some(open_rel_end) = spaced_word(rest, after_mark, &BLOCK_OPEN_TAILS) {
                return Some((close.start, close.end, open_start + open_rel_end));
            }
        }
        pos = close.end;
    }
    None
}

fn next_respell_value_end(
    spans: &mut Vec<(Span, bool)>,
    scanned_at: &mut usize,
    text: &str,
    from: usize,
) -> Option<(Span, bool)> {
    while spans.last().is_none_or(|(s, _)| s.start < from) && *scanned_at < text.len() {
        match respell::value_end(text, *scanned_at, Markers::default()) {
            Some(hit) => {
                spans.push(hit);
                *scanned_at = hit.0.end;
            }
            None => *scanned_at = text.len(),
        }
    }
    let idx = spans.partition_point(|(s, _)| s.start < from);
    spans.get(idx).copied()
}

/// Lazy monotonic index for scanning spelled DSML blocks across one buffer without rescanning tails.
#[derive(Default)]
pub(crate) struct SpelledScan {
    exact_params: Vec<Span>,
    exact_params_at: usize,
    boundaries: Vec<(usize, usize, usize)>,
    boundaries_at: usize,
    exact_tail: HashMap<usize, Extent>,
    respell_params: Vec<(Span, bool)>,
    respell_params_at: usize,
    respell_tail: HashMap<usize, Option<Option<usize>>>,
}

impl SpelledScan {
    pub(crate) fn value_end(&mut self, text: &str, from: usize) -> Option<(Span, bool)> {
        next_respell_value_end(&mut self.respell_params, &mut self.respell_params_at, text, from)
    }

    fn exact_param_close(&mut self, text: &str, from: usize) -> Option<Span> {
        while self.exact_params.last().is_none_or(|s| s.start < from) && self.exact_params_at < text.len() {
            match marked_param_close(text, self.exact_params_at, Markers::default()) {
                Some(hit) => {
                    self.exact_params.push(hit);
                    self.exact_params_at = hit.end;
                }
                None => self.exact_params_at = text.len(),
            }
        }
        let idx = self.exact_params.partition_point(|s| s.start < from);
        self.exact_params.get(idx).copied()
    }

    fn boundary(&mut self, text: &str, from: usize, raw_end: usize) -> Option<usize> {
        while self.boundaries.last().is_none_or(|&(cs, _, _)| cs < from) && self.boundaries_at < text.len() {
            match next_boundary(text, self.boundaries_at) {
                Some(hit) => {
                    self.boundaries.push(hit);
                    self.boundaries_at = hit.2;
                }
                None => self.boundaries_at = text.len(),
            }
        }
        let idx = self.boundaries.partition_point(|&(cs, _, _)| cs < from);
        self.boundaries.get(idx).copied().filter(|&(_, _, oe)| oe <= raw_end).map(|(_, ce, _)| ce)
    }

    /// Cached equivalent of `block_extent(&text[at..], Markers::default().respelled(), true)` at a block open tag.
    pub(crate) fn exact_extent_at(&mut self, text: &str, at: usize) -> Extent {
        let Probe::Ok(open) = block_tag_at(text, at, false) else {
            return Extent::Open;
        };
        let markers = Markers::default().respelled();
        let mut pos = open.end;
        let mut visited = Vec::new();
        let abs = loop {
            if let Some(&cached) = self.exact_tail.get(&pos) {
                break cached;
            }
            let rest_start = text.len() - pystr::lstrip(&text[pos..]).len();
            if rest_start == text.len() {
                break Extent::Open;
            }
            let event = match probe_structural_at(text, rest_start, markers) {
                Probe::Ok(ev) => ev,
                Probe::More => break Extent::Open,
                Probe::No => break Extent::Text(rest_start),
            };
            match event {
                BlockEvent::BlockClose(s) => break Extent::Closed(s.end),
                BlockEvent::InvokeOpen(h) => pos = h.span.end,
                BlockEvent::InvokeClose(s) => pos = s.end,
                BlockEvent::ParamOpen(h) => {
                    let close = self.exact_param_close(text, h.end);
                    let raw_end = close.map_or(text.len(), |c| c.start);
                    if let Some(end) = self.boundary(text, h.end, raw_end) {
                        break Extent::Crossed(end);
                    }
                    let Some(close) = close else { break Extent::Open };
                    pos = close.end;
                    visited.push(pos);
                }
            }
        };
        for p in visited {
            self.exact_tail.insert(p, abs);
        }
        match abs {
            Extent::Open => Extent::Open,
            Extent::Closed(end) => Extent::Closed(end - at),
            Extent::Crossed(end) => Extent::Crossed(end - at),
            Extent::Text(end) => Extent::Text(end - at),
        }
    }

    /// Cached stop offset (relative to `at`) of `respell(&text[at..], Markers::default())`.
    pub(crate) fn respell_stop_at(&mut self, text: &str, at: usize) -> Option<Option<usize>> {
        let (spans, scanned_at, tail) =
            (&mut self.respell_params, &mut self.respell_params_at, &mut self.respell_tail);
        let mut next_close = |from: usize| next_respell_value_end(spans, scanned_at, text, from);
        respell::stop_at(text, at, &mut next_close, tail).map(|stop| stop.map(|end| end - at))
    }
}

/// Check whether `calls_text` is still inside an unclosed DSML calls block.
pub(crate) fn block_is_open(calls_text: &str, markers: Markers<'_>) -> bool {
    block_extent(calls_text, markers, false) == Extent::Open
}

/// True if `rest` is the start of a DSML marker that the text cuts.
pub(crate) fn starts_marker(rest: &str) -> bool {
    MARK.starts_with(rest)
}

/// The value of a respelled parameter tag, and if it is text. The schema decides the type: a declared string is text,
/// unless the value is JSON of another declared type. A JSON string after a colon gives its content.
fn untyped_value(raw: &str, tag: ParamTag, schema: &Value, root: &Value, b: &mut WorkBudget) -> ToolResult<(String, bool)> {
    let value = pyjson::loads_report(raw, dsml_json_options()).ok();
    if let (ParamTag::Colon, Some((Value::Str(text), tainted))) = (tag, &value) {
        // The text of a broken escape is a replacement character, which the model did not write.
        if *tainted {
            return Err(malformed("a parameter has a broken Unicode escape.", "parameter_json"));
        }
        return Ok((text.clone(), true));
    }
    let declared = crate::tools::schema::types(schema, root, 0, b)?;
    let raw = if tag == ParamTag::Colon { raw.trim_start_matches([' ', '\t']) } else { raw };
    let other = value.is_some_and(|(value, _)| !matches!(value, Value::Str(_)) && fits_types(&value, declared));
    Ok((raw.to_string(), declared.has("string") && !other))
}

/// Shared parameter coercion + schema validation used by both `parse_dsml_block` and `ToolCallStream`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn coerce_and_validate_param(
    raw: &str,
    is_string: bool,
    schema: &Value,
    root: &Value,
    strict: bool,
    b: &mut WorkBudget,
    mut soft: Soft<'_>,
) -> ToolResult<Value> {
    let load_opts = if strict { crate::tools::output::strict_json() } else { dsml_json_options() };
    if !is_string {
        if let Err(err) = pyjson::loads_report(raw, load_opts) {
            if err.is_too_deep() {
                let fake = nested_past_limit(raw.trim_start().starts_with('{'));
                if let Err(depth_err) = json_value(&fake, false, 1) {
                    if let Some(list) = soft.as_deref_mut() {
                        list.push("parameter_json");
                        return Ok(Value::str(raw));
                    }
                    return Err(depth_err);
                }
            } else if strict && err.0 == "duplicate JSON field" {
                return Err(malformed("duplicate JSON key in strict parameter.", "parameter_json"));
            }
        }
    }
    let declared = crate::tools::schema::types(schema, root, 0, b)?;
    let allowed = if !declared.is_empty() {
        Some(declared)
    } else {
        let resolved_prop = resolve(schema, root, 0, b)?;
        schema_types_with_root_budget(Some(resolved_prop), Some(root), b)?
    };
    let (parsed, tainted) = param_value_with_types(raw, is_string, allowed, load_opts);
    let parsed = match json_value(&parsed, tainted, 1) {
        Ok(()) => parsed,
        Err(error) => {
            if let Some(list) = soft.as_deref_mut() {
                list.push("parameter_json");
                Value::str(raw)
            } else {
                return Err(error);
            }
        }
    };
    if !matches(&parsed, schema, root, b)? {
        unchecked(&mut soft, "schema_mismatch", "a parameter does not match its advertised schema.")?;
    }
    Ok(parsed)
}

/// Strict schema-aware parser for `ToolOutput(Flavor::DeepseekV41)`.
///
/// `text` starts with optional newlines followed by `<｜DSML｜ calls>` (or `tool_calls` / `function_calls`).
pub fn parse_dsml_block(
    text: &str,
    definitions: &Definitions,
    b: &mut WorkBudget,
    soft: Soft<'_>,
) -> ToolResult<Vec<Value>> {
    parse_marked_block(text, definitions, b, soft, Markers::default(), Ends::All, false)
}

/// The end tags that a block can lack. A call without its end tags must fit its schema and must not be strict.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ends {
    All,
    /// An invoke can end at the next invoke or at the block end.
    Invoke,
    /// The turn ended: also the last end tags.
    Turn,
}

fn push_call(calls: &mut Vec<Value>, call: Value) -> ToolResult<()> {
    if calls.len() == 128 {
        return Err(malformed("at most 128 calls are supported.", "too_many_calls"));
    }
    calls.push(call);
    Ok(())
}

/// literal: ordinary tokens spell the block. Its names must be the exact names of tools that are not strict.
pub(crate) fn parse_marked_block(
    text: &str,
    definitions: &Definitions,
    b: &mut WorkBudget,
    mut soft: Soft<'_>,
    markers: Markers<'_>,
    ends: Ends,
    literal: bool,
) -> ToolResult<Vec<Value>> {
    let faults = soft.as_ref().map_or(0, |s| s.len());
    let mut unended = false;
    let start_slice = text.trim_start_matches('\n');
    let markers = markers.after(text.len() - start_slice.len());
    let Some(open) = block_tag(start_slice, 0, start_slice.len(), false) else {
        return Err(malformed("expected a DSML calls opening tag.", "function_tag"));
    };
    if open.start != 0 || !markers.at(1) {
        return Err(malformed("expected a DSML calls opening tag.", "function_tag"));
    }

    let mut calls: Vec<Value> = Vec::new();
    let mut pos = open.end;
    let mut closed_block = false;
    let mut current_name: Option<String> = None;
    let mut current_args = Dict::new();
    let mut current_strict = false;
    let mut any_strict = false;
    let mut current_root: &Value = &EMPTY_DICT;
    let mut current_props: &Value = &EMPTY_DICT;
    let mut current_first_soft: usize = 0;

    let finalize_invoke = |name: String,
                               args: Dict,
                               root: &Value,
                               strict: bool,
                               first_soft: usize,
                               soft: &mut Soft<'_>,
                               b: &mut WorkBudget|
     -> ToolResult<Value> {
        let mut invoke_soft = if strict { None } else { soft.as_deref_mut() };
        if !matches(&Value::Dict(args.clone()), root, root, b)?
            && invoke_soft.as_ref().is_none_or(|s| s.len() == first_soft)
        {
            unchecked(&mut invoke_soft, "schema_mismatch", "arguments do not match the advertised object schema.")?;
        }
        call_value(new_call_id(), &name, &args)
    };

    while let Some((event, event_pos)) = next_structural_event(start_slice, pos, markers) {
        if current_name.is_none() && !pystr::strip(&start_slice[pos..event_pos]).is_empty() {
            return Err(malformed("unexpected text inside DSML calls block.", "function_tag"));
        }
        let ends_invoke = matches!(event, BlockEvent::BlockClose(_) | BlockEvent::InvokeOpen(_));
        if ends_invoke && ends != Ends::All && !current_strict && pystr::strip(&start_slice[pos..event_pos]).is_empty() {
            if let Some(name) = current_name.take() {
                let args = std::mem::take(&mut current_args);
                let call = finalize_invoke(name, args, current_root, false, current_first_soft, &mut soft, b)?;
                push_call(&mut calls, call)?;
                unended = true;
            }
        }
        match event {
            BlockEvent::BlockClose(span) => {
                if current_name.is_some() {
                    return Err(malformed("an invoke end tag is missing.", "incomplete_call"));
                }
                // Accept one closing Markdown fence, but not prose or a second envelope.
                if !matches!(pystr::strip(&start_slice[span.end..]), "" | "```") {
                    return Err(malformed("unexpected text after the DSML calls block.", "unexpected_text"));
                }
                closed_block = true;
                break;
            }
            BlockEvent::InvokeOpen(head) => {
                if current_name.is_some() {
                    return Err(malformed("an invoke end tag is missing.", "incomplete_call"));
                }
                let raw_name = head.name.trim();
                if raw_name.is_empty() {
                    return Err(malformed("expected a function name.", "function_tag"));
                }
                let resolved_name = if literal {
                    definitions.get_key_value(raw_name).map(|(name, _)| name.as_str())
                } else {
                    resolve_definition_name(definitions, raw_name)
                };
                let final_name = resolved_name.unwrap_or(raw_name).to_string();
                let definition = resolved_name.and_then(|n| definitions.get(n));
                current_strict = definition.is_some_and(|d| matches!(d.get("strict"), Some(Value::Bool(true))));
                any_strict |= current_strict;
                if literal && current_strict {
                    return Err(malformed("a strict call needs the DSML control tokens.", "function_tag"));
                }
                let mut invoke_soft = if current_strict { None } else { soft.as_deref_mut() };
                if definition.is_none() {
                    if pass_name(&final_name) {
                        unchecked(&mut invoke_soft, "unknown_function", "the function is not advertised.")?;
                    } else {
                        unchecked(&mut None, "unknown_function", "the function is not advertised.")?;
                    }
                }
                current_root = match definition {
                    Some(d) => dict_get(d, "parameters", &EMPTY_DICT)?,
                    None => &EMPTY_DICT,
                };
                let resolved_root = resolve(current_root, current_root, 0, b)?;
                current_props = match resolved_root {
                    Value::Dict(_) => dict_get(resolved_root, "properties", &EMPTY_DICT)?,
                    _ => &EMPTY_DICT,
                };
                current_first_soft = soft.as_ref().map_or(0, |s| s.len());
                current_args = Dict::new();
                current_name = Some(final_name);
                pos = head.span.end;
            }
            BlockEvent::InvokeClose(span) => {
                let Some(name) = current_name.take() else {
                    return Err(malformed("unexpected invoke end tag.", "function_tag"));
                };
                if !pystr::strip(&start_slice[pos..event_pos]).is_empty() {
                    return Err(malformed("unexpected text between DSML parameters.", "parameter_tag"));
                }
                let call = finalize_invoke(
                    name,
                    std::mem::take(&mut current_args),
                    current_root,
                    current_strict,
                    current_first_soft,
                    &mut soft,
                    b,
                )?;
                push_call(&mut calls, call)?;
                pos = span.end;
            }
            BlockEvent::ParamOpen(head) => {
                if current_name.is_none() {
                    return Err(malformed("parameter tag outside DSML invoke.", "parameter_tag"));
                }
                if head.name.is_empty() {
                    return Err(malformed("expected a parameter name.", "parameter_tag"));
                }
                if !pystr::strip(&start_slice[pos..event_pos]).is_empty() {
                    return Err(malformed("unexpected text between DSML parameters.", "parameter_tag"));
                }
                let Some(close) = marked_param_close(start_slice, head.end, markers) else {
                    return Err(malformed("a parameter end tag is missing.", "incomplete_call"));
                };
                if current_args.contains_key(&head.name) {
                    return Err(malformed("parameter names must be unique.", "duplicate_parameter"));
                }
                let prop = dict_get(current_props, &head.name, &EMPTY_DICT)?;
                let raw = &start_slice[head.end..close.start];
                let inside = markers.after(head.end);
                if param_crosses_block_boundary(raw, inside)
                    || (ends != Ends::All
                        && value_holds_parameter(raw, inside, current_props, |name| {
                            name == head.name || current_args.contains_key(name)
                        }))
                {
                    return Err(malformed("a parameter end tag is missing.", "incomplete_call"));
                }
                let invoke_soft = if current_strict { None } else { soft.as_deref_mut() };
                let (raw, is_string) = match head.tag {
                    ParamTag::Typed => (Cow::Borrowed(raw), head.is_string),
                    _ if current_strict => {
                        return Err(malformed("a strict call needs the string attribute.", "parameter_tag"));
                    }
                    // Text before a string attribute damages the tag. The attribute is not part of the value.
                    _ if pystr::lstrip(raw).starts_with("string=") => {
                        return Err(malformed("a parameter tag is damaged.", "parameter_tag"));
                    }
                    tag => {
                        let (text, is_string) = untyped_value(raw, tag, prop, current_root, b)?;
                        (Cow::Owned(text), is_string)
                    }
                };
                let value =
                    coerce_and_validate_param(&raw, is_string, prop, current_root, current_strict, b, invoke_soft)?;
                current_args.insert(head.name, value);
                pos = close.end;
            }
        }
    }

    if !closed_block {
        let rest = pystr::strip(&start_slice[pos..]);
        let tag = start_slice.len() - pystr::lstrip(&start_slice[pos..]).len();
        let only_end_tags = MARK_CLOSE.starts_with(rest)
            || (rest.starts_with(MARK_CLOSE) && matches!(probe_structural_at(start_slice, tag, markers), Probe::More));
        if ends != Ends::Turn || !only_end_tags || any_strict {
            return Err(malformed("the DSML tool block is not closed.", "incomplete_call"));
        }
        if let Some(name) = current_name.take() {
            let call = finalize_invoke(name, current_args, current_root, false, current_first_soft, &mut soft, b)?;
            push_call(&mut calls, call)?;
        }
        unended = true;
    }
    if unended && soft.as_ref().is_some_and(|s| s.len() > faults) {
        return Err(malformed("a call without its end tags does not fit its schema.", "incomplete_call"));
    }
    if calls.is_empty() {
        return Err(malformed("the DSML tool block holds no call.", "function_tag"));
    }
    Ok(calls)
}

/// Incremental state step used by `crate::tools::stream::ToolCallStream` for `Flavor::DeepseekV41`.
#[derive(Clone, Debug, Default)]
pub(crate) struct DsmlStreamState {
    pub(crate) block_opened: bool,
    pub(crate) block_closed: bool,
    closing_fence: bool,
    pub(crate) pos: usize,
    pub(crate) param_scan_from: usize,
    pub(crate) in_invoke: bool,
    pub(crate) pending_param: Option<ParamHead>,
    pub(crate) current_args: Dict,
}

impl DsmlStreamState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(
        &mut self,
        body: &str,
        markers: Markers<'_>,
        request: &crate::tools::output::ToolRequest,
        definitions: &Definitions,
        calls: &mut Vec<crate::tools::output::SentCall>,
        name_buf: &mut String,
        strict: &mut bool,
        keys: &mut HashSet<String>,
        budget: &mut WorkBudget,
        deltas: &mut Vec<Value>,
    ) -> ToolResult<bool> {
        if !self.block_opened {
            let Some(open) = block_tag(body, 0, body.len(), false) else {
                return Err(ToolError::Stopped);
            };
            if !markers.at(open.start + 1) || !body[..open.start].bytes().all(|b| b == b'\n') {
                return Err(ToolError::Stopped);
            }
            self.block_opened = true;
            self.pos = open.end;
            return Ok(true);
        }
        if self.block_closed {
            let rest = pystr::lstrip(&body[self.pos..]);
            self.pos = body.len() - rest.len();
            if rest.is_empty() {
                return Ok(false);
            }
            if self.closing_fence {
                return Err(ToolError::Stopped);
            }
            if rest.starts_with("```") {
                self.closing_fence = true;
                self.pos += 3;
                return Ok(true);
            }
            return if "```".starts_with(rest) { Ok(false) } else { Err(ToolError::Stopped) };
        }

        if let Some(param) = self.pending_param.clone() {
            let search_from = self.param_scan_from.max(param.end);
            let Some(close) = marked_param_close(body, search_from, markers) else {
                self.param_scan_from =
                    floor_char_boundary(body, body.len().saturating_sub(PARAM_CLOSE_LOOKBACK)).max(param.end);
                return Ok(false);
            };
            let raw = &body[param.end..close.start];
            if param_crosses_block_boundary(raw, markers.after(param.end)) {
                return Err(ToolError::Stopped);
            }
            let schema = dict_get(&definitions[name_buf.as_str()], "parameters", &EMPTY_DICT)?;
            let resolved_root = resolve(schema, schema, 0, &mut WorkBudget::new())?;
            let properties = match resolved_root {
                Value::Dict(_) => dict_get(resolved_root, "properties", &EMPTY_DICT)?,
                _ => &EMPTY_DICT,
            };
            let prop = dict_get(properties, &param.name, &EMPTY_DICT)?;
            let mut soft = Vec::new();
            let soft_opt = if *strict { None } else { Some(&mut soft) };
            let parsed = coerce_and_validate_param(raw, param.is_string, prop, schema, *strict, budget, soft_opt)?;
            let mut piece = String::new();
            write_arg_fragment(&mut piece, keys.len() == 1, &param.name, &parsed).map_err(ToolError::Value)?;
            let idx = calls.len() - 1;
            calls[idx].sent.push_str(&piece);
            push_args_delta(deltas, idx, &piece);
            self.current_args.insert(param.name, parsed);
            self.pending_param = None;
            self.pos = close.end;
            self.param_scan_from = close.end;
            return Ok(true);
        }

        let rest = &body[self.pos..];
        let stripped = pystr::lstrip(rest);
        if stripped.is_empty() {
            self.pos = body.len();
            return Ok(false);
        }
        self.pos += rest.len() - stripped.len();
        if !body[self.pos..].starts_with('<') {
            return Err(ToolError::Stopped);
        }
        let event = match probe_structural_at(body, self.pos, markers) {
            Probe::Ok(ev) => ev,
            Probe::More => return Ok(false),
            Probe::No => return Err(ToolError::Stopped),
        };
        match event {
            BlockEvent::BlockClose(span) => {
                if self.in_invoke {
                    return Err(ToolError::Stopped);
                }
                self.pos = span.end;
                self.block_closed = true;
                Ok(true)
            }
            BlockEvent::InvokeOpen(head) => {
                if self.in_invoke {
                    return Err(ToolError::Stopped);
                }
                let raw_name = head.name.trim();
                let Some(resolved) = resolve_definition_name(definitions, raw_name) else {
                    return Err(ToolError::Stopped);
                };
                let choice = &request.tool_choice;
                let named_other = matches!(choice, Value::Dict(_)) && request.choice_name() != Some(resolved);
                if choice.as_str() == Some("none")
                    || calls.len() >= 128
                    || named_other
                    || (!request.parallel_tool_calls && !calls.is_empty())
                {
                    return Err(ToolError::Stopped);
                }
                let def = &definitions[resolved];
                *strict = matches!(def.get("strict"), Some(Value::Bool(true)));
                let schema = dict_get(def, "parameters", &EMPTY_DICT)?;
                resolve(schema, schema, 0, budget)?;
                *name_buf = resolved.to_string();
                keys.clear();
                self.current_args.clear();
                let id = new_call_id();
                let idx = calls.len();
                calls.push(crate::tools::output::SentCall {
                    id: id.clone(),
                    name: resolved.to_string(),
                    sent: String::new(),
                });
                push_open_delta(deltas, idx, &id, resolved);
                self.in_invoke = true;
                self.pos = head.span.end;
                Ok(true)
            }
            BlockEvent::InvokeClose(span) => {
                if !self.in_invoke {
                    return Err(ToolError::Stopped);
                }
                if *strict {
                    let schema = dict_get(&definitions[name_buf.as_str()], "parameters", &EMPTY_DICT)?;
                    if !matches(&Value::Dict(self.current_args.clone()), schema, schema, budget)? {
                        return Err(ToolError::Stopped);
                    }
                }
                let idx = calls.len() - 1;
                let tail = if keys.is_empty() { "{}" } else { "}" };
                calls[idx].sent.push_str(tail);
                push_args_delta(deltas, idx, tail);
                self.in_invoke = false;
                self.current_args.clear();
                self.pos = span.end;
                Ok(true)
            }
            BlockEvent::ParamOpen(head) => {
                if !self.in_invoke || head.name.is_empty() || keys.contains(&head.name) {
                    return Err(ToolError::Stopped);
                }
                keys.insert(head.name.clone());
                self.pos = head.end;
                self.param_scan_from = head.end;
                self.pending_param = Some(head);
                Ok(true)
            }
        }
    }
}
