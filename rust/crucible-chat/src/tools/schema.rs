//! server/schema_limits.py (WorkBudget), server/tool_schema.py (resolve, types, check_schema, matches) and
//! server/json_values.py (json_value). The caches of WorkBudget key on object identity in Python; here they key on
//! the address of the schema value, which lives as long as the budget (the request's tool definitions), and on a
//! fixed number for the values that CPython keeps as one object (True, False, None, the small ints): see [ident].
use super::{dict_get, py_items, ToolError, ToolResult, EMPTY_DICT, TRUE};
use crate::fold_hasher::FoldHasher;
use crate::value::{py_cmp_num, py_eq, Value};
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;

/// schema_limits.py (v0.42.11).
pub const MAX_SCHEMA_WORK: i64 = 262144;
pub const MAX_SCHEMA_DEPTH: usize = 64;
pub const MAX_SCHEMA_NODES: usize = 65536;
pub const MAX_GRAMMAR_SCHEMA_WORK: i64 = 16384;
pub const MAX_GRAMMAR_SCHEMA_NODES: usize = 4096;
pub const MAX_SCHEMA_BYTES: usize = 512 * 1024;
pub const MAX_SCHEMA_REFERENCES: usize = 512;
pub const MAX_REFERENCE_CHAIN: usize = 32;
const JSON_DEPTH: usize = 64;

/// The start of every schema_limits.SchemaLimitError message. SchemaLimitError is a ValueError, so it travels as
/// ToolError::Value (every caller that catches ValueError catches it too); [is_schema_limit] tells it apart.
const LIMIT_PREFIX: &str = "The JSON schema exceeds the schema limit ";

/// schema_limits.SchemaLimitError(f"The JSON schema exceeds the schema limit {detail}").
pub fn limit_error(detail: &str) -> ToolError {
    ToolError::Value(format!("{LIMIT_PREFIX}{detail}"))
}

/// isinstance(error, SchemaLimitError).
pub fn is_schema_limit(error: &ToolError) -> bool {
    matches!(error, ToolError::Value(m) if m.starts_with(LIMIT_PREFIX))
}

/// A set of JSON schema type names (tool_schema.TYPES).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TypeSet(u8);

const TYPE_NAMES: [&str; 7] = ["string", "integer", "number", "boolean", "object", "array", "null"];

impl TypeSet {
    pub const STRING: TypeSet = TypeSet(1);
    pub fn of(name: &str) -> Option<TypeSet> {
        TYPE_NAMES.iter().position(|t| *t == name).map(|i| TypeSet(1 << i))
    }
    pub fn has(self, name: &str) -> bool {
        TypeSet::of(name).is_some_and(|t| self.0 & t.0 != 0)
    }
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
    pub fn union(self, other: TypeSet) -> TypeSet {
        TypeSet(self.0 | other.0)
    }
}

type PairKey = (usize, usize);

// Within one matches() call the input is an immutable tree. Its nodes have distinct addresses,
// even for equal small integers. A new scope separates calls that reuse the same storage.
type MatchKey = (usize, usize, u64, usize);

/// The keys hold addresses, counters and the few fixed numbers of [ident], never client text: no secret seed.
type AddressHashes = BuildHasherDefault<FoldHasher>;

fn addr(v: &Value) -> usize {
    v as *const Value as usize
}

/// id(value) as the caches of WorkBudget see it: CPython keeps one object for True, False, None and the ints from -5
/// to 256 (json.loads gives those objects), so two such schemas share a cache entry; every other value is its own
/// object. The fixed numbers are below any address.
fn ident(v: &Value) -> usize {
    match v {
        Value::Bool(true) => 1,
        Value::Bool(false) => 2,
        Value::Null => 3,
        Value::Int(i) if (-5..=256).contains(i) => (*i + 21) as usize,
        _ => addr(v),
    }
}

/// schema_limits.WorkBudget: the work, depth, node counts and caches of the schema checks of one request or model
/// output.
#[derive(Debug)]
pub struct WorkBudget {
    max_nodes: usize,
    max_work: i64,
    node_limit_name: &'static str,
    work_limit_name: &'static str,
    remaining: i64,
    nodes: usize,
    bytes: usize,
    references: usize,
    instance: u64,
    schema_cache: HashMap<PairKey, usize, AddressHashes>,
    types_cache: HashMap<PairKey, (TypeSet, usize), AddressHashes>,
    matches_cache: HashMap<MatchKey, (bool, usize), AddressHashes>,
    schema_active: HashSet<PairKey, AddressHashes>,
    types_active: HashSet<PairKey, AddressHashes>,
    matches_active: HashSet<MatchKey, AddressHashes>,
    frames: Vec<[usize; 2]>,
}

impl Default for WorkBudget {
    fn default() -> Self {
        WorkBudget::with_limits(MAX_SCHEMA_NODES, MAX_SCHEMA_WORK, "MAX_SCHEMA_NODES", "MAX_SCHEMA_WORK")
    }
}

/// WorkBudget.clone: the limits and the counters, not the caches.
impl Clone for WorkBudget {
    fn clone(&self) -> Self {
        let mut copy =
            WorkBudget::with_limits(self.max_nodes, self.max_work, self.node_limit_name, self.work_limit_name);
        copy.remaining = self.remaining;
        copy.nodes = self.nodes;
        copy.bytes = self.bytes;
        copy.references = self.references;
        copy
    }
}

/// One item of WorkBudget.inspect's stack: a value, or a dict key (a str with no children).
enum Inspected<'a> {
    Value(&'a Value),
    Key,
}

impl WorkBudget {
    pub fn new() -> Self {
        Self::default()
    }

    /// WorkBudget(max_nodes=..., max_work=..., node_limit_name=..., work_limit_name=...).
    pub fn with_limits(
        max_nodes: usize,
        max_work: i64,
        node_limit_name: &'static str,
        work_limit_name: &'static str,
    ) -> Self {
        WorkBudget {
            max_nodes,
            max_work,
            node_limit_name,
            work_limit_name,
            remaining: max_work,
            nodes: 0,
            bytes: 0,
            references: 0,
            instance: 0,
            schema_cache: HashMap::default(),
            types_cache: HashMap::default(),
            matches_cache: HashMap::default(),
            schema_active: HashSet::default(),
            types_active: HashSet::default(),
            matches_active: HashSet::default(),
            frames: Vec::new(),
        }
    }

    pub fn visit(&mut self, depth: usize) -> ToolResult<()> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(limit_error(&format!("MAX_SCHEMA_DEPTH = {MAX_SCHEMA_DEPTH} (nesting levels).")));
        }
        self.remaining -= 1;
        if self.remaining < 0 {
            return Err(limit_error(&format!("{} = {} (validation work steps).", self.work_limit_name, self.max_work)));
        }
        for frame in &mut self.frames {
            frame[1] = frame[1].max(depth);
        }
        Ok(())
    }

    /// The counters (remaining work, nodes, bytes, references), for tests.
    pub fn counters(&self) -> (i64, usize, usize, usize) {
        (self.remaining, self.nodes, self.bytes, self.references)
    }

    fn nodes_error(&self) -> ToolError {
        limit_error(&format!("{} = {} (JSON nodes across request schemas).", self.node_limit_name, self.max_nodes))
    }

    /// WorkBudget.inspect: count the JSON nodes, the $ref entries and the compact bytes of one schema (the counts add
    /// up across the schemas of a request).
    pub fn inspect(&mut self, schema: &Value) -> ToolResult<()> {
        let mut pending = vec![(Inspected::Value(schema), 0usize)];
        while let Some((item, depth)) = pending.pop() {
            self.visit(depth)?;
            self.nodes += 1;
            if self.nodes > self.max_nodes {
                return Err(self.nodes_error());
            }
            let children = match item {
                Inspected::Value(Value::Dict(d)) => 2 * d.len(),
                Inspected::Value(Value::List(l)) => l.len(),
                _ => 0,
            };
            if self.nodes + pending.len() + children > self.max_nodes {
                return Err(self.nodes_error());
            }
            match item {
                Inspected::Value(Value::Dict(d)) => {
                    self.references += usize::from(d.contains_key("$ref"));
                    if self.references > MAX_SCHEMA_REFERENCES {
                        return Err(limit_error(&format!(
                            "MAX_SCHEMA_REFERENCES = {MAX_SCHEMA_REFERENCES} ($ref entries)."
                        )));
                    }
                    for value in d.values() {
                        pending.push((Inspected::Key, depth + 1));
                        pending.push((Inspected::Value(value), depth + 1));
                    }
                }
                Inspected::Value(Value::List(l)) => pending.extend(l.iter().map(|v| (Inspected::Value(v), depth + 1))),
                _ => {}
            }
        }
        let bytes = crate::pyjson::compact_len(schema).map_err(|e| ToolError::Value(e.to_string()))?;
        if crate::surrogates::active().is_some() && holds_surrogate(schema) {
            // A lone surrogate of the request body: .encode("utf-8") raises UnicodeEncodeError (a ValueError).
            return Err(ToolError::Value("'utf-8' codec can't encode a surrogate: surrogates not allowed".into()));
        }
        self.bytes += bytes;
        if self.bytes > MAX_SCHEMA_BYTES {
            return Err(limit_error(&format!("MAX_SCHEMA_BYTES = {MAX_SCHEMA_BYTES} (bytes of compact UTF-8 JSON).")));
        }
        Ok(())
    }

    /// WorkBudget.memo for the "schema" cache (check_schema).
    fn memo_schema(
        &mut self,
        key: PairKey,
        depth: usize,
        compute: impl FnOnce(&mut Self) -> ToolResult<()>,
    ) -> ToolResult<()> {
        self.visit(depth)?;
        if let Some(&height) = self.schema_cache.get(&key) {
            self.visit(depth + height)?;
            return Ok(());
        }
        if !self.schema_active.insert(key) {
            return Err(ToolError::Value("cyclic schema references are not supported".into()));
        }
        self.frames.push([depth, depth]);
        let result = compute(self);
        let frame = self.frames.pop().expect("pushed above");
        self.schema_active.remove(&key);
        result?;
        self.schema_cache.insert(key, frame[1] - depth);
        Ok(())
    }

    fn new_instance(&mut self) -> u64 {
        self.instance += 1;
        self.instance
    }

    /// WorkBudget.memo for the "types" cache.
    fn memo_types(
        &mut self,
        key: PairKey,
        depth: usize,
        compute: impl FnOnce(&mut Self) -> ToolResult<TypeSet>,
    ) -> ToolResult<TypeSet> {
        self.visit(depth)?;
        if let Some(&(result, height)) = self.types_cache.get(&key) {
            self.visit(depth + height)?;
            return Ok(result);
        }
        if !self.types_active.insert(key) {
            return Err(ToolError::Value("cyclic schema references are not supported".into()));
        }
        self.frames.push([depth, depth]);
        let result = compute(self);
        let frame = self.frames.pop().expect("pushed above");
        self.types_active.remove(&key);
        let result = result?;
        self.types_cache.insert(key, (result, frame[1] - depth));
        Ok(result)
    }

    /// WorkBudget.memo for the "matches" cache.
    fn memo_matches(
        &mut self,
        key: MatchKey,
        depth: usize,
        compute: impl FnOnce(&mut Self) -> ToolResult<bool>,
    ) -> ToolResult<bool> {
        self.visit(depth)?;
        if let Some(&(result, height)) = self.matches_cache.get(&key) {
            self.visit(depth + height)?;
            return Ok(result);
        }
        if !self.matches_active.insert(key) {
            return Err(ToolError::Value("cyclic schema references are not supported".into()));
        }
        self.frames.push([depth, depth]);
        let result = compute(self);
        let frame = self.frames.pop().expect("pushed above");
        self.matches_active.remove(&key);
        let result = result?;
        self.matches_cache.insert(key, (result, frame[1] - depth));
        Ok(result)
    }
}

/// True when a text or a key of the value has a lone surrogate. The walk keeps its own stack, so a deep value cannot
/// overflow the stack of the thread.
fn holds_surrogate(value: &Value) -> bool {
    use crate::surrogates::has_surrogate;
    let mut pending = Vec::with_capacity(crate::pyjson::WALK_CAPACITY);
    pending.push(value);
    while let Some(value) = pending.pop() {
        let found = match value {
            Value::Str(text) => has_surrogate(text),
            Value::List(items) => {
                pending.extend(items);
                false
            }
            Value::Dict(map) => {
                if map.keys().any(|key| has_surrogate(key)) {
                    return true;
                }
                pending.extend(map.values());
                false
            }
            _ => false,
        };
        if found {
            return true;
        }
    }
    false
}

/// Follow one unescaped JSON Pointer token. Only arrays require an index (RFC 6901, section 4).
pub fn pointer_child<'a>(node: &'a Value, token: &str) -> Option<&'a Value> {
    match node {
        Value::Dict(fields) => fields.get(token),
        Value::List(items) => match token.as_bytes() {
            b"0" => items.first(),
            [b'1'..=b'9', ..] => items.get(token.parse::<usize>().ok()?),
            _ => None,
        },
        _ => None,
    }
}

/// tool_schema.resolve: follow local "$ref" pointers.
pub fn resolve<'a>(schema: &'a Value, root: &'a Value, depth: usize, b: &mut WorkBudget) -> ToolResult<&'a Value> {
    b.visit(0)?;
    if depth > MAX_REFERENCE_CHAIN {
        return Err(limit_error(&format!("MAX_REFERENCE_CHAIN = {MAX_REFERENCE_CHAIN} (reference chain depth).")));
    }
    let Some(reference) = schema.as_dict().and_then(|d| d.get("$ref")) else { return Ok(schema) };
    let Some(reference) = reference.as_str().filter(|r| r.starts_with("#/")) else {
        return Err(ToolError::Value("only local JSON schema references are supported".into()));
    };
    let mut target = root;
    for part in reference[2..].split('/') {
        b.visit(0)?;
        let key = part.replace("~1", "/").replace("~0", "~");
        target = pointer_child(target, &key).ok_or_else(|| value_error("a local schema reference is missing"))?;
    }
    resolve(target, root, depth + 1, b)
}

/// tool_schema.types: the declared types of a schema (empty: any type).
pub fn types(schema: &Value, root: &Value, depth: usize, b: &mut WorkBudget) -> ToolResult<TypeSet> {
    b.memo_types((ident(root), ident(schema)), depth, |b| schema_types(schema, root, depth, b))
}

/// tool_schema.check_schema: refuse a schema that the server cannot check (ValueError or TypeError), within the
/// limits of the budget.
pub fn check_schema(schema: &Value, root: &Value, depth: usize, b: &mut WorkBudget) -> ToolResult<()> {
    b.memo_schema((ident(root), ident(schema)), depth, |b| validate_schema_node(schema, root, depth, b))
}

fn value_error(message: &str) -> ToolError {
    ToolError::Value(message.to_string())
}

/// tool_schema.validate_schema_node.
fn validate_schema_node(schema: &Value, root: &Value, depth: usize, b: &mut WorkBudget) -> ToolResult<()> {
    let d = match schema {
        Value::Bool(_) => return Ok(()),
        Value::Dict(d) => d,
        _ => return Err(value_error("a schema must be an object or boolean")),
    };
    types(schema, root, 0, b)?;
    let resolved = resolve(schema, root, 0, b)?;
    if !std::ptr::eq(resolved, schema) {
        check_schema(resolved, root, depth + 1, b)?;
    }
    match d.get("required") {
        None => {}
        Some(Value::List(names)) if names.iter().all(|n| matches!(n, Value::Str(_))) => {}
        Some(_) => return Err(value_error("schema required must be a list of names")),
    }
    let mut children: Vec<&Value> = match d.get("properties") {
        None => vec![],
        Some(Value::Dict(p)) => p.values().collect(),
        Some(_) => return Err(value_error("schema properties must be an object")),
    };
    for key in ["$defs", "definitions"] {
        match d.get(key) {
            None => {}
            Some(Value::Dict(defs)) => children.extend(defs.values()),
            Some(_) => return Err(value_error("schema definitions must be an object")),
        }
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        match d.get(key) {
            None => {}
            Some(Value::List(items)) if !items.is_empty() => children.extend(items),
            Some(_) => return Err(value_error("schema alternatives must be nonempty lists")),
        }
    }
    for key in ["additionalProperties", "not", "additionalItems"] {
        if let Some(child) = d.get(key) {
            children.push(child);
        }
    }
    match d.get("items") {
        None => {}
        Some(Value::List(items)) => children.extend(items),
        Some(item) => children.push(item),
    }
    match d.get("prefixItems") {
        None => {}
        Some(Value::List(items)) => children.extend(items),
        Some(_) => return Err(value_error("schema prefixItems must be a list of schemas")),
    }
    for child in children {
        check_schema(child, root, depth + 1, b)?;
    }
    for key in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
        if d.get(key).is_some_and(|v| !matches!(v, Value::Int(_) | Value::Big(_) | Value::Float(_))) {
            return Err(value_error("schema numeric bounds must be numbers"));
        }
    }
    for key in ["minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties"] {
        let bad = match d.get(key) {
            None => false,
            Some(Value::Int(i)) => *i < 0,
            Some(Value::Big(text)) => text.starts_with('-'),
            Some(_) => true,
        };
        if bad {
            return Err(value_error("schema size bounds must be nonnegative integers"));
        }
    }
    if d.get("enum").is_some_and(|e| !matches!(e, Value::List(items) if !items.is_empty())) {
        return Err(value_error("schema enum must be a nonempty list"));
    }
    Ok(())
}

/// types() of a value that only lives during the call (a str from iterating a str or a dict): the original's
/// visits, no cache entry (its address can be reused).
fn types_of_temporary(schema: &Value, root: &Value, depth: usize, b: &mut WorkBudget) -> ToolResult<TypeSet> {
    debug_assert!(!matches!(schema, Value::Dict(_)));
    b.visit(depth)?;
    resolve(schema, root, 0, b)?;
    Ok(TypeSet::default())
}

fn schema_types(schema: &Value, root: &Value, depth: usize, b: &mut WorkBudget) -> ToolResult<TypeSet> {
    let schema = resolve(schema, root, 0, b)?;
    let Some(d) = schema.as_dict() else { return Ok(TypeSet::default()) };
    if let Some(declared) = d.get("type").filter(|v| !v.is_null()) {
        let choices = match declared {
            Value::List(items) => items.as_slice(),
            other => std::slice::from_ref(other),
        };
        let mut set = TypeSet::default();
        for item in choices {
            match item.as_str().and_then(TypeSet::of) {
                Some(t) => set = set.union(t),
                None => return Err(ToolError::Value("unsupported JSON schema type".into())),
            }
        }
        return Ok(set);
    }
    let branches = match d.get("anyOf") {
        Some(v) => Some(v),
        None => d.get("oneOf"),
    };
    if let Some(branches) = branches.filter(|v| v.truthy()) {
        // A branch without a type (true, {}, a const) takes any type: then so does the whole anyOf.
        let items = py_items(branches)?;
        let borrowed = matches!(items, std::borrow::Cow::Borrowed(_));
        let mut found = Vec::with_capacity(items.len());
        for branch in items.iter() {
            found.push(if borrowed {
                types(branch, root, depth + 1, b)?
            } else {
                types_of_temporary(branch, root, depth + 1, b)?
            });
        }
        if found.iter().any(|t| t.is_empty()) {
            return Ok(TypeSet::default());
        }
        return Ok(found.into_iter().fold(TypeSet::default(), TypeSet::union));
    }
    if d.contains_key("properties") {
        return Ok(TypeSet::of("object").expect("a type name"));
    }
    Ok(TypeSet::default())
}

/// tool_schema.category.
pub fn category(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Int(_) | Value::Big(_) => "integer",
        Value::Float(f) if f.is_finite() && f.fract() == 0.0 => "integer",
        Value::Float(_) => "number",
        Value::Str(_) => "string",
        Value::Dict(_) => "object",
        Value::List(_) => "array",
    }
}

fn is_number(v: &Value) -> bool {
    matches!(v, Value::Bool(_) | Value::Int(_) | Value::Big(_) | Value::Float(_))
}

/// a < b (or the other comparisons) on two Python numbers; TypeError when one is not a number. NaN: false.
fn compare(a: &Value, b: &Value, test: fn(std::cmp::Ordering) -> bool) -> ToolResult<bool> {
    if !is_number(a) || !is_number(b) {
        return Err(ToolError::Type(format!(
            "'<' not supported between instances of '{}' and '{}'",
            a.type_name(),
            b.type_name()
        )));
    }
    Ok(py_cmp_num(a, b).is_some_and(test))
}

/// tool_schema.matches: true when the value matches the schema (the subset of JSON schema that the server checks).
pub fn matches(value: &Value, schema: &Value, root: &Value, b: &mut WorkBudget) -> ToolResult<bool> {
    let scope = b.new_instance();
    matches_at(value, schema, root, 0, b, scope)
}

fn matches_at(
    value: &Value,
    schema: &Value,
    root: &Value,
    depth: usize,
    b: &mut WorkBudget,
    scope: u64,
) -> ToolResult<bool> {
    // Recursion only borrows value itself or a child from its list or dict. Do not use
    // ident(value): its shared scalar IDs would merge paths and change work accounting.
    let key = (ident(root), ident(schema), scope, addr(value));
    b.memo_matches(key, depth, |b| match_schema_node(value, schema, root, depth, b, scope))
}

/// matches() of a schema that only lives during the call: resolve gives the value back, which is not a schema.
fn matches_temporary(depth: usize, b: &mut WorkBudget) -> ToolResult<bool> {
    b.visit(depth)?;
    b.visit(0)?;
    Err(ToolError::Value("a schema must be an object or boolean".into()))
}

fn match_parts(
    value: &Value,
    parts: &Value,
    root: &Value,
    depth: usize,
    b: &mut WorkBudget,
    scope: u64,
    mut on_result: impl FnMut(bool) -> Option<bool>,
) -> ToolResult<Option<bool>> {
    let items = py_items(parts)?;
    let borrowed = matches!(items, std::borrow::Cow::Borrowed(_));
    for part in items.iter() {
        let result = if borrowed {
            matches_at(value, part, root, depth + 1, b, scope)?
        } else {
            matches_temporary(depth + 1, b)?
        };
        if let Some(stop) = on_result(result) {
            return Ok(Some(stop));
        }
    }
    Ok(None)
}

fn match_schema_node(
    value: &Value,
    schema: &Value,
    root: &Value,
    depth: usize,
    b: &mut WorkBudget,
    scope: u64,
) -> ToolResult<bool> {
    let schema = resolve(schema, root, 0, b)?;
    let d = match schema {
        Value::Bool(x) => return Ok(*x),
        Value::Dict(d) => d,
        _ => return Err(ToolError::Value("a schema must be an object or boolean".into())),
    };
    let declared = types(schema, root, 0, b)?;
    let actual = category(value);
    if !declared.is_empty() && !declared.has(actual) && !(actual == "integer" && declared.has("number")) {
        return Ok(false);
    }
    if let Some(choices) = d.get("enum") {
        let mut any = false;
        for item in py_items(choices)?.iter() {
            if same_json(value, item, b, depth)? {
                any = true;
                break;
            }
        }
        if !any {
            return Ok(false);
        }
    }
    if let Some(constant) = d.get("const") {
        if !same_json(value, constant, b, depth)? {
            return Ok(false);
        }
    }
    if let Some(parts) = d.get("anyOf") {
        let hit = match_parts(value, parts, root, depth, b, scope, |r| r.then_some(true))?;
        if hit.is_none() {
            return Ok(false);
        }
    }
    if let Some(parts) = d.get("allOf") {
        let miss = match_parts(value, parts, root, depth, b, scope, |r| (!r).then_some(false))?;
        if miss.is_some() {
            return Ok(false);
        }
    }
    if let Some(parts) = d.get("oneOf") {
        let mut count = 0;
        match_parts(value, parts, root, depth, b, scope, |r| {
            count += usize::from(r);
            None
        })?;
        if count != 1 {
            return Ok(false);
        }
    }
    if let Some(not) = d.get("not") {
        if matches_at(value, not, root, depth + 1, b, scope)? {
            return Ok(false);
        }
    }
    match value {
        Value::Dict(_) => object_matches(value, schema, root, depth, b, scope),
        Value::List(_) => array_matches(value, schema, root, depth, b, scope),
        Value::Str(s) => string_matches(s, schema),
        Value::Int(_) | Value::Big(_) | Value::Float(_) => number_matches(value, schema),
        _ => Ok(true),
    }
}

fn object_matches(
    value: &Value,
    schema: &Value,
    root: &Value,
    depth: usize,
    b: &mut WorkBudget,
    scope: u64,
) -> ToolResult<bool> {
    let Value::Dict(object) = value else { unreachable!("object_matches takes a dict") };
    let empty_list = Value::List(Vec::new());
    for key in py_items(dict_get(schema, "required", &empty_list)?)?.iter() {
        match key {
            Value::Str(k) if object.contains_key(k) => {}
            Value::List(_) | Value::Dict(_) => {
                return Err(ToolError::Type(format!("unhashable type: '{}'", key.type_name())))
            }
            _ => return Ok(false),
        }
    }
    let properties = dict_get(schema, "properties", &EMPTY_DICT)?;
    let additional = dict_get(schema, "additionalProperties", &TRUE)?;
    for (key, item) in object {
        let child = dict_get(properties, key, additional)?;
        if !matches_at(item, child, root, depth + 1, b, scope)? {
            return Ok(false);
        }
    }
    let len = Value::Int(object.len() as i64);
    let zero = Value::Int(0);
    if !compare(&len, dict_get(schema, "minProperties", &zero)?, |o| o.is_ge())? {
        return Ok(false);
    }
    compare(&len, dict_get(schema, "maxProperties", &len)?, |o| o.is_le())
}

fn array_matches(
    value: &Value,
    schema: &Value,
    root: &Value,
    depth: usize,
    b: &mut WorkBudget,
    scope: u64,
) -> ToolResult<bool> {
    let Value::List(list) = value else { unreachable!("array_matches takes a list") };
    let len = Value::Int(list.len() as i64);
    let zero = Value::Int(0);
    if !compare(dict_get(schema, "minItems", &zero)?, &len, |o| o.is_le())?
        || !compare(&len, dict_get(schema, "maxItems", &len)?, |o| o.is_le())?
    {
        return Ok(false);
    }
    let items = dict_get(schema, "items", &TRUE)?;
    let prefix = schema.get("prefixItems").and_then(Value::as_list);
    let additional = dict_get(schema, "additionalItems", &TRUE)?;
    for (index, item) in list.iter().enumerate() {
        let child = if let Some(prefix) = prefix {
            prefix.get(index).unwrap_or(items)
        } else if let Value::List(positional) = items {
            positional.get(index).unwrap_or(additional)
        } else {
            items
        };
        if !matches_at(item, child, root, depth + 1, b, scope)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn string_matches(value: &str, schema: &Value) -> ToolResult<bool> {
    let len = Value::Int(value.chars().count() as i64);
    let zero = Value::Int(0);
    // The template advertises patterns. Do not run untrusted regular expressions here.
    Ok(compare(dict_get(schema, "minLength", &zero)?, &len, |o| o.is_le())?
        && compare(&len, dict_get(schema, "maxLength", &len)?, |o| o.is_le())?)
}

fn number_matches(value: &Value, schema: &Value) -> ToolResult<bool> {
    let d = schema.as_dict().expect("a dict schema");
    type Rule = (&'static str, fn(std::cmp::Ordering) -> bool);
    let rules: [Rule; 4] = [
        ("minimum", |o| o.is_lt()),
        ("maximum", |o| o.is_gt()),
        ("exclusiveMinimum", |o| o.is_le()),
        ("exclusiveMaximum", |o| o.is_ge()),
    ];
    for (name, fails) in rules {
        if let Some(bound) = d.get(name) {
            if compare(value, bound, fails)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// tool_schema.same_json: JSON equality where 1 and 1.0 are the same and true is not 1.
pub fn same_json(left: &Value, right: &Value, b: &mut WorkBudget, depth: usize) -> ToolResult<bool> {
    b.visit(depth)?;
    let (first, second) = (category(left), category(right));
    let numbers = |c: &str| c == "integer" || c == "number";
    if first != second && !(numbers(first) && numbers(second)) {
        return Ok(false);
    }
    match (left, right) {
        (Value::Dict(l), Value::Dict(r)) => {
            if l.len() != r.len() || !l.keys().all(|k| r.contains_key(k)) {
                return Ok(false);
            }
            for (key, item) in l {
                if !same_json(item, &r[key.as_str()], b, depth + 1)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (Value::List(l), Value::List(r)) => {
            if l.len() != r.len() {
                return Ok(false);
            }
            for (x, y) in l.iter().zip(r) {
                if !same_json(x, y, b, depth + 1)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Ok(py_eq(left, right)),
    }
}

/// A stand-in for a parsed value that nests deeper than pyjson reads (JsonError::is_too_deep): a list, or with dict
/// a dict, nested one level past the json_value limit. json_value refuses it with the nesting error, as it refuses
/// the real value, so the stand-in never leaves the check.
pub fn nested_past_limit(dict: bool) -> Value {
    let mut value = Value::Null;
    for _ in 0..=JSON_DEPTH {
        value =
            if dict { Value::Dict([(String::new(), value)].into_iter().collect()) } else { Value::List(vec![value]) };
    }
    value
}

/// json_values.json_value: a finite JSON value of at most 64 levels (ApiError otherwise). tainted: the value holds a
/// lone surrogate (pyjson::loads_report), which fails Python's UTF-8 check.
pub fn json_value(value: &Value, tainted: bool, depth: usize) -> ToolResult<()> {
    if tainted {
        // The original walks in order and stops at the first fault; a deeper nesting fault comes first only when
        // it sits before the surrogate, which the value no longer shows. Both are the same ApiError class.
        json_value(value, false, depth)?;
        return Err(ToolError::Api("Text must contain valid Unicode.".into()));
    }
    if depth > JSON_DEPTH {
        return Err(ToolError::Api("JSON nesting must not exceed 64 levels.".into()));
    }
    let unicode = |text: &str| {
        // A lone surrogate of the request body (crate::surrogates): value.encode("utf-8") raises.
        if crate::surrogates::has_surrogate(text) {
            return Err(ToolError::Api("Text must contain valid Unicode.".into()));
        }
        Ok(())
    };
    match value {
        Value::Float(f) if !f.is_finite() => Err(ToolError::Api("Use finite JSON values only.".into())),
        Value::Str(s) => unicode(s),
        Value::List(items) => items.iter().try_for_each(|item| json_value(item, false, depth + 1)),
        Value::Dict(d) => d.iter().try_for_each(|(key, item)| {
            // The key is checked at depth + 1 too: a str key fails only past the nesting limit.
            if depth + 1 > JSON_DEPTH {
                return Err(ToolError::Api("JSON nesting must not exceed 64 levels.".into()));
            }
            unicode(key)?;
            json_value(item, false, depth + 1)
        }),
        _ => Ok(()),
    }
}

/// tool_output.whole_numbers: integral floats of at most 2**53 in magnitude become ints (1.0 -> 1, -0.0 -> 0).
pub fn whole_numbers(value: &Value) -> Value {
    const WHOLE_LIMIT: f64 = 9_007_199_254_740_992.0;
    match value {
        Value::Float(f) if f.is_finite() && f.fract() == 0.0 && f.abs() <= WHOLE_LIMIT => Value::Int(*f as i64),
        Value::Dict(d) => Value::Dict(d.iter().map(|(k, v)| (k.clone(), whole_numbers(v))).collect()),
        Value::List(items) => Value::List(items.iter().map(whole_numbers).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyjson;

    fn v(text: &str) -> Value {
        pyjson::loads(text).unwrap()
    }

    #[test]
    fn match_cache_has_fixed_size_keys_for_a_long_const_path() {
        // Fail before matching if keys can own path buffers again.
        const { assert!(!std::mem::needs_drop::<MatchKey>()) }
        let key = "k".repeat(120_000);
        let zeros = ["0"; 1000].join(",");
        let parts = ["{}"; 15].join(",");
        let text = format!(
            r#"{{"const":{{"{key}":[{zeros}]}},"additionalProperties":{{"type":"array","items":{{"allOf":[{parts}]}}}}}}"#
        );
        assert_eq!(text.len(), 122_121);
        let root = v(&text);
        let mut rest = root.as_dict().unwrap().clone();
        let input = rest.shift_remove("const").unwrap();
        let mut budget = WorkBudget::new();
        assert!(matches(&input, &Value::Dict(rest), &root, &mut budget).unwrap());
        // Equal small integers still occupy different paths. Each gets the item and all 15 branches.
        assert_eq!(budget.matches_cache.len(), 2 + 1000 * 16);
        assert!(budget.matches_active.is_empty());
        let bytes = budget.matches_cache.capacity() * size_of::<(MatchKey, (bool, usize))>();
        assert!(bytes < 2 * 1024 * 1024, "{bytes} bytes of cache entries");
    }

    #[test]
    fn local_references_select_array_elements() {
        let root = v(r##"{"type":"object","properties":{
            "value":{"anyOf":[{"type":"string"},{"type":"integer"}]},
            "copy":{"$ref":"#/properties/value/anyOf/0"}
        }}"##);
        let mut b = WorkBudget::new();
        check_schema(&root, &root, 0, &mut b).unwrap();
        assert!(matches(&v(r#"{"copy":"abc"}"#), &root, &root, &mut b).unwrap());
        assert!(!matches(&v(r#"{"copy":42}"#), &root, &root, &mut b).unwrap());
    }

    #[test]
    fn array_indices_and_object_keys_can_alternate() {
        let root = v(r##"{"$defs":{"01":{"anyOf":[false,{"properties":{"a/b~":{"type":"integer"}}}]}}}"##);
        let link = v(r##"{"$ref":"#/$defs/01/anyOf/1/properties/a~1b~0"}"##);
        let target = resolve(&link, &root, 0, &mut WorkBudget::new()).unwrap();
        assert_eq!(target.get("type").and_then(Value::as_str), Some("integer"));
    }

    #[test]
    fn array_references_require_an_in_bounds_decimal_index() {
        let root = v(r#"{"anyOf":[true,false]}"#);
        for index in ["", "00", "01", "+1", "-0", "-", " 0", "1a", "１", "2", "18446744073709551616"] {
            let link = v(&format!(r##"{{"$ref":"#/anyOf/{index}"}}"##));
            let err = resolve(&link, &root, 0, &mut WorkBudget::new()).unwrap_err();
            assert_eq!(err, ToolError::Value("a local schema reference is missing".into()), "{index:?}");
        }
    }

    #[test]
    fn types_and_matches_follow_the_python_rules() {
        let root = v(r##"{"type":"object","properties":{"a":{"$ref":"#/$defs/n"}},"required":["a"],
            "$defs":{"n":{"type":["integer","null"],"minimum":1}}}"##);
        let mut b = WorkBudget::new();
        let props = resolve(&root, &root, 0, &mut b).unwrap().get("properties").unwrap();
        let a = props.get("a").unwrap();
        let t = types(a, &root, 0, &mut b).unwrap();
        assert!(t.has("integer") && t.has("null") && !t.has("string"));
        assert!(matches(&v(r#"{"a": 2}"#), &root, &root, &mut b).unwrap());
        assert!(matches(&v(r#"{"a": 2.0}"#), &root, &root, &mut b).unwrap());
        assert!(!matches(&v(r#"{"a": 0}"#), &root, &root, &mut b).unwrap());
        assert!(!matches(&v(r#"{"a": true}"#), &root, &root, &mut b).unwrap());
        assert!(!matches(&v(r#"{}"#), &root, &root, &mut b).unwrap());
    }

    /// The counters of Python's WorkBudget after inspect and after check_schema (notes/budget_counts.py): the shared
    /// True schema costs a cache hit, as id(True) is one object.
    #[test]
    fn inspect_and_check_schema_count_as_python() {
        let cases = [
            (r#"{"type":"object","properties":{"a":true,"b":true,"c":false}}"#, 262133, 262125, 11, 60, 0),
            (
                r##"{"type":"object","properties":{"v":{"$ref":"#/$defs/d"}},"$defs":{"d":{"anyOf":[{"type":"integer"},{"type":"string"}]}}}"##,
                262123,
                262087,
                21,
                120,
                1,
            ),
            (r#"{"items":[true,{"type":"array","items":true}],"not":true}"#, 262133, 262120, 11, 57, 0),
        ];
        for (text, after_inspect, after_check, nodes, bytes, refs) in cases {
            let schema = v(text);
            let mut b = WorkBudget::new();
            b.inspect(&schema).unwrap();
            assert_eq!(b.counters().0, after_inspect, "{text}");
            check_schema(&schema, &schema, 0, &mut b).unwrap();
            assert_eq!(b.counters(), (after_check, nodes, bytes, refs), "{text}");
        }
    }

    fn reference_dag(keyword: &str, depth: usize) -> Value {
        let mut defs = String::from(r#""d0":{"type":"integer"}"#);
        for level in 1..=depth {
            let refs = vec![format!(r##"{{"$ref":"#/$defs/d{}"}}"##, level - 1); 4].join(",");
            defs.push_str(&format!(r#","d{level}":{{"{keyword}":[{refs}]}}"#));
        }
        v(&format!(
            r##"{{"type":"object","properties":{{"value":{{"$ref":"#/$defs/d{depth}"}}}},"$defs":{{{defs}}}}}"##
        ))
    }

    /// test_tool_schema_budget.py test_review_reference_dags_are_linear.
    #[test]
    fn reference_dags_are_linear() {
        for keyword in ["allOf", "anyOf", "oneOf"] {
            let root = reference_dag(keyword, 20);
            let mut b = WorkBudget::new();
            b.inspect(&root).unwrap();
            check_schema(&root, &root, 0, &mut b).unwrap();
            let value = root.get("properties").unwrap().get("value").unwrap();
            let t = types(value, &root, 0, &mut WorkBudget::new()).unwrap();
            assert_eq!(t.has("integer") && !t.has("string"), keyword != "allOf");
            assert_eq!(t.is_empty(), keyword == "allOf");
            assert_eq!(matches(&Value::Int(1), value, &root, &mut WorkBudget::new()).unwrap(), keyword != "oneOf");
            assert!(!matches(&Value::str("wrong"), value, &root, &mut WorkBudget::new()).unwrap());
        }
    }

    /// test_tool_schema_budget.py test_depth_and_reference_chain_limits and test_limits_rejected_before_submit.
    #[test]
    fn limits_have_the_python_messages() {
        let mut defs = String::from(r#""d0":{"type":"integer"}"#);
        for i in 1..34 {
            defs.push_str(&format!(r##","d{i}":{{"$ref":"#/$defs/d{}"}}"##, i - 1));
        }
        let root = v(&format!(
            r##"{{"type":"object","properties":{{"value":{{"$ref":"#/$defs/d33"}}}},"$defs":{{{defs}}}}}"##
        ));
        let value = root.get("properties").unwrap().get("value").unwrap();
        let error = types(value, &root, 0, &mut WorkBudget::new()).unwrap_err();
        assert!(is_schema_limit(&error));
        assert_eq!(
            error,
            ToolError::Value(
                "The JSON schema exceeds the schema limit MAX_REFERENCE_CHAIN = 32 (reference chain depth).".into()
            )
        );
        let mut deep = String::from("true");
        for _ in 0..65 {
            deep = format!(r#"{{"items":{deep}}}"#);
        }
        let error = WorkBudget::new().inspect(&v(&deep)).unwrap_err();
        assert_eq!(
            error,
            ToolError::Value("The JSON schema exceeds the schema limit MAX_SCHEMA_DEPTH = 64 (nesting levels).".into())
        );
        let wide = v(&format!(r#"{{"description":"{}"}}"#, "x".repeat(MAX_SCHEMA_BYTES)));
        let error = WorkBudget::new().inspect(&wide).unwrap_err();
        assert!(error.to_string().contains("MAX_SCHEMA_BYTES = 524288 (bytes of compact UTF-8 JSON)."));
        let props: Vec<String> = (0..=MAX_GRAMMAR_SCHEMA_NODES / 2).map(|i| format!(r#""p{i}":true"#)).collect();
        let many = v(&format!(r#"{{"properties":{{{}}}}}"#, props.join(",")));
        let mut grammar = WorkBudget::with_limits(
            MAX_GRAMMAR_SCHEMA_NODES,
            MAX_GRAMMAR_SCHEMA_WORK,
            "MAX_GRAMMAR_SCHEMA_NODES",
            "MAX_GRAMMAR_SCHEMA_WORK",
        );
        let error = grammar.clone().inspect(&many).unwrap_err();
        assert_eq!(
            error.to_string(),
            "ValueError: The JSON schema exceeds the schema limit MAX_GRAMMAR_SCHEMA_NODES = 4096 (JSON nodes across \
             request schemas)."
        );
        assert!(WorkBudget::new().inspect(&many).is_ok());
        let refs: Vec<&str> = vec![r##"{"$ref":"#/$defs/d"}"##; MAX_SCHEMA_REFERENCES + 1];
        let many_refs = v(&format!(r#"{{"$defs":{{"d":true}},"allOf":[{}]}}"#, refs.join(",")));
        let error = WorkBudget::new().inspect(&many_refs).unwrap_err();
        assert!(error.to_string().ends_with("MAX_SCHEMA_REFERENCES = 512 ($ref entries)."));
        let looped =
            v(r##"{"type":"object","$defs":{"loop":{"$ref":"#/$defs/loop"}},"allOf":[{"$ref":"#/$defs/loop"}]}"##);
        let error = check_schema(&looped, &looped, 0, &mut grammar).unwrap_err();
        assert!(error.to_string().contains("MAX_REFERENCE_CHAIN"), "{error}");
    }

    /// test_tool_schema_budget.py test_fuzz_invalid_schemas_return_400 (the schema part) and
    /// test_unused_definitions_are_validated.
    #[test]
    fn invalid_schemas_are_value_errors() {
        let invalid = [
            r#"{"$ref":"external.json"}"#,
            r##"{"$ref":"#/$defs/missing"}"##,
            r#"{"type":0}"#,
            r#"{"type":"wrong"}"#,
            r#"{"anyOf":[]}"#,
            r#"{"allOf":"wrong"}"#,
            r#"{"required":[0]}"#,
            r#"{"maxItems":-1}"#,
            r#"{"properties":[]}"#,
            r#"{"minimum":true}"#,
            r#"{"enum":[]}"#,
            r#"{"items":[1]}"#,
        ];
        for (index, bad) in invalid.iter().enumerate() {
            for keyword in ["allOf", "anyOf", "oneOf"] {
                let mut root = reference_dag(keyword, 1 + index % 9);
                if let Value::Dict(d) = &mut root {
                    if let Some(Value::Dict(defs)) = d.get_mut("$defs") {
                        defs.insert("d0".into(), v(bad));
                    }
                }
                let error = check_schema(&root, &root, 0, &mut WorkBudget::new()).unwrap_err();
                assert!(matches!(error, ToolError::Value(_) | ToolError::Type(_)), "{bad}: {error}");
                assert!(!is_schema_limit(&error), "{bad}: {error}");
            }
        }
        let unused = v(r#"{"type":"object","$defs":{"unused":{"type":"invalid"}}}"#);
        assert!(check_schema(&unused, &unused, 0, &mut WorkBudget::new()).is_err());
    }

    /// WorkBudget.clone keeps the counters and drops the caches.
    #[test]
    fn clone_keeps_counters() {
        let schema = v(r#"{"type":"object","properties":{"a":true}}"#);
        let mut b = WorkBudget::new();
        b.inspect(&schema).unwrap();
        let copy = b.clone();
        assert_eq!(copy.counters(), b.counters());
    }

    #[test]
    fn json_value_limits() {
        assert!(json_value(&v("[1, 2.5, {\"a\": null}]"), false, 1).is_ok());
        assert!(json_value(&Value::Float(f64::INFINITY), false, 1).is_err());
        let deep = |n: usize| v(&format!("{}{}", "[".repeat(n), "]".repeat(n)));
        assert!(json_value(&deep(64), false, 1).is_ok());
        assert!(json_value(&deep(65), false, 1).is_err());
        assert!(json_value(&deep(65), false, 0).is_ok());
    }

    #[test]
    fn prefix_items_subtrees_are_validated() {
        for bad in [
            r#"{"type": "array", "items": true, "prefixItems": [{"type": [["x"]]}]}"#,
            r#"{"type": "array", "items": true, "prefixItems": [1]}"#,
            r#"{"type": "array", "items": true, "prefixItems": [{"minItems": -1}]}"#,
            r#"{"type": "array", "items": true, "prefixItems": [{"$ref": "external.json"}]}"#,
            r#"{"type": "array", "items": true, "prefixItems": 42}"#,
            r#"{"type": "array", "items": true, "prefixItems": "bad"}"#,
        ] {
            let schema = v(bad);
            let err = check_schema(&schema, &schema, 0, &mut WorkBudget::new()).expect_err("invalid prefixItems");
            assert!(matches!(err, ToolError::Value(_) | ToolError::Type(_)), "{bad}: {err}");
            assert!(!is_schema_limit(&err), "{bad}: {err}");
        }
        let good = v(r#"{"type": "array", "items": true, "prefixItems": [{"type": "string"}, {"type": "integer"}]}"#);
        assert!(check_schema(&good, &good, 0, &mut WorkBudget::new()).is_ok());
    }

    /// The deepest value that pyjson reads needs no more stack than a flat one.
    #[test]
    fn a_surrogate_in_the_deepest_value_is_found_with_a_small_stack() {
        use crate::{properties::with_small_stack, surrogates};
        const LEVELS: usize = 900;
        let base = surrogates::candidates().next().unwrap();
        let lone = surrogates::stand_in(0xd800, base);
        for (text, expected) in [(String::from("a"), false), (lone.to_string(), true)] {
            let list = v(&format!(r#"{}"{text}"{}"#, "[".repeat(LEVELS), "]".repeat(LEVELS)));
            let dict = v(&format!(r#"{}"{text}"{}"#, r#"{"k":"#.repeat(LEVELS), "}".repeat(LEVELS)));
            for value in [list, dict] {
                let found = with_small_stack(|| {
                    surrogates::set(Some(base));
                    holds_surrogate(&value)
                });
                assert_eq!(found, expected);
            }
        }
    }

    #[test]
    fn a_schema_with_a_lone_surrogate_is_refused_and_its_bytes_are_those_of_the_text() {
        use crate::surrogates;
        let _scope = surrogates::Scope::request();
        let base = surrogates::candidates().next().unwrap();
        let lone = surrogates::stand_in(0xd800, base);
        let with = |text: &str| pyjson::loads(&format!(r#"{{"enum": [1, -2.5, "é\n"], "description": "{text}"}}"#)).unwrap();
        let texts = [with("a"), with(&lone.to_string()), Value::Dict([(lone.to_string(), Value::Bool(true))].into_iter().collect())];
        for active in [None, Some(base)] {
            surrogates::set(active);
            for (i, schema) in texts.iter().enumerate() {
                let mut budget = WorkBudget::new();
                let result = budget.inspect(schema);
                if active.is_some() && i > 0 {
                    assert!(matches!(result, Err(ToolError::Value(m)) if m.contains("surrogates not allowed")));
                } else {
                    assert_eq!(result, Ok(()));
                    assert_eq!(budget.counters().2, pyjson::dumps_compact(schema).unwrap().len());
                }
            }
        }
    }
}
