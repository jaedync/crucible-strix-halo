//! The typed value of a DSML parameter: the JSON types that its schema allows, and the coercion of its raw text.
use super::markup::ParamTag;
use crate::pyjson::{self, DumpOptions, Duplicates, LoadOptions};
use crate::pystr;
use crate::tools::output::{unchecked, Soft};
use crate::tools::schema::{json_value, matches, nested_past_limit, resolve, TypeSet, WorkBudget};
use crate::tools::{malformed, ToolResult};
use crate::value::Value;
use std::collections::{HashMap, HashSet};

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

pub(super) fn lenient_param_value(raw: &str, is_string: bool, prop: Option<&Value>, root: Option<&Value>) -> Value {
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

pub(super) fn write_arg_fragment(out: &mut String, first: bool, key: &str, value: &Value) -> Result<(), String> {
    let compact = pyjson::dumps_with(value, &DumpOptions::compact()).map_err(|e| e.to_string())?;
    out.push(if first { '{' } else { ',' });
    pyjson::write_string(out, key, false);
    out.push(':');
    out.push_str(&compact);
    Ok(())
}

/// The value of a respelled parameter tag, and if it is text. The schema decides the type: a declared string is text,
/// unless the value is JSON of another declared type. A JSON string after a colon gives its content.
pub(super) fn untyped_value(raw: &str, tag: ParamTag, schema: &Value, root: &Value, b: &mut WorkBudget) -> ToolResult<(String, bool)> {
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
pub(super) fn coerce_and_validate_param(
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
