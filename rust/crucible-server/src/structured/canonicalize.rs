//! Rewrites the `allOf` and `oneOf` forms that have an exact grammar into the keywords that the engine takes. The
//! engine reads neither keyword, so every other form is a 400 that names the keyword and its place.
//!
//! `allOf`: one branch with annotations beside it is that branch, and object schemas merge into one object schema.
//! `oneOf`: branches that no value can match in pairs are an `anyOf`.
use super::format_grammar::{SCHEMA_LISTS, SCHEMA_MAPS, SCHEMA_ONE};
use super::grammar_limits::{check_branches, over};
use super::schema_exact::{refuse, REFUSED, VALUE};
use super::schema_path::{ref_tokens, Path};
use crate::error::ApiError;
use crucible_chat::tools::schema::{pointer_child, MAX_GRAMMAR_SCHEMA_WORK, MAX_REFERENCE_CHAIN, MAX_SCHEMA_DEPTH};
use crucible_chat::value::py_eq;
use crucible_chat::{Dict, Value};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// Keywords that bind references. A branch with one of them does not move to another place.
const SCOPE: [&str; 4] = ["$defs", "definitions", "$id", "id"];
/// The keywords of an object schema that merge with those of another branch.
const OBJECT_KEYWORDS: [&str; 4] = ["type", "properties", "required", "additionalProperties"];

/// The schema with each `allOf` and `oneOf` rewritten; the schema itself when it has none.
pub(crate) fn canonicalize<'a>(schema: &'a Value, field: &str) -> Result<Cow<'a, Value>, ApiError> {
    if !schema_nodes(schema).any(|node| node.get("allOf").is_some() || node.get("oneOf").is_some()) {
        return Ok(Cow::Borrowed(schema));
    }
    let mut rewrite = Rewrite { root: schema, field, work: 0, bytes: 0 };
    let out = rewrite.node(schema, &mut Path::default(), 0).map_err(|mut error| {
        error.param = Some(field.to_string());
        error
    })?;
    // A strict tool root or a const or enum check can follow a reference before the grammar checks it.
    // Rewriting removes branch arrays. Merging objects can also replace an unconstrained property with a
    // narrower one at the same path. A reference to that property still means the original schema.
    let targets: HashSet<_> = schema_nodes(&out).map(std::ptr::from_ref).collect();
    let missing = || {
        ApiError::param("A $ref does not name a schema after rewriting allOf or oneOf.", field)
            .with_code("constraint_keyword")
    };
    for reference in schema_nodes(&out).filter_map(|node| node.get("$ref")?.as_str()) {
        let path = reference.strip_prefix("#/").ok_or_else(missing)?;
        let (mut old, mut new) = (schema, &out);
        for part in path.split('/') {
            rewrite.charge(1)?;
            let key = part.replace("~1", "/").replace("~0", "~");
            old = pointer_child(old, &key).ok_or_else(missing)?;
            new = pointer_child(new, &key).ok_or_else(missing)?;
        }
        if !targets.contains(&std::ptr::from_ref(new)) {
            return Err(missing());
        }
        if takes_every_value(old) && !takes_every_value(new) {
            return Err(
                ApiError::param("Merging allOf narrows the target of a $ref.", field).with_code("constraint_keyword")
            );
        }
    }
    Ok(Cow::Owned(out))
}

/// Visit all schema locations that a finite value check can reach, even under keywords
/// the grammar later refuses. A literal inside a const or an enum is not a schema.
fn schema_nodes(schema: &Value) -> impl Iterator<Item = &Value> {
    let mut pending = vec![schema];
    std::iter::from_fn(move || {
        let node = pending.pop()?;
        if let Value::Dict(d) = node {
            for (key, value) in d {
                let name = key.as_str();
                match value {
                    Value::Dict(children) if SCHEMA_MAPS.contains(&name) => pending.extend(children.values()),
                    Value::List(children)
                        if SCHEMA_LISTS.contains(&name) || matches!(name, "items" | "allOf" | "oneOf") =>
                    {
                        pending.extend(children)
                    }
                    _ if SCHEMA_ONE.contains(&name) || matches!(name, "not" | "additionalItems") => pending.push(value),
                    _ => {}
                }
            }
        }
        Some(node)
    })
    .filter(|node| matches!(node, Value::Dict(_) | Value::Bool(_)))
}

/// The number of JSON values and estimated byte footprint of `value`.
fn measure(value: &Value) -> (usize, usize) {
    let (mut nodes, mut bytes, mut pending) = (0usize, 0usize, vec![value]);
    while let Some(node) = pending.pop() {
        nodes += 1;
        match node {
            Value::Str(text) => bytes = bytes.saturating_add(text.len()).saturating_add(2),
            Value::Big(text) => bytes = bytes.saturating_add(text.len()),
            Value::Dict(d) => {
                bytes = bytes.saturating_add(2);
                for (key, child) in d {
                    bytes = bytes.saturating_add(key.len()).saturating_add(4);
                    pending.push(child);
                }
            }
            Value::List(items) => {
                bytes = bytes.saturating_add(2).saturating_add(items.len());
                pending.extend(items);
            }
            Value::Null | Value::Bool(_) | Value::Int(_) | Value::Float(_) => {
                bytes = bytes.saturating_add(8);
            }
        }
    }
    (nodes, bytes)
}

/// The first keyword of `d` that limits a value or binds a reference; None for annotations only.
fn keyword_of(d: &Dict) -> Option<&'static str> {
    VALUE.iter().chain(&REFUSED).chain(&SCOPE).copied().find(|key| d.contains_key(*key))
}

fn takes_every_value(schema: &Value) -> bool {
    match schema {
        Value::Bool(all) => *all,
        Value::Dict(d) => keyword_of(d).is_none(),
        _ => false,
    }
}

/// The same JSON value. Python's 1 == True does not hold here.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Dict(x), Value::Dict(y)) => {
            x.len() == y.len() && x.iter().all(|(key, value)| y.get(key).is_some_and(|other| same(value, other)))
        }
        (Value::List(x), Value::List(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Bool(_), _) | (_, Value::Bool(_)) => false,
        _ => py_eq(a, b),
    }
}

/// The same schema without regard to the annotations of its top level.
fn same_schema(a: &Value, b: &Value) -> bool {
    let limits = |key: &str| VALUE.contains(&key) || REFUSED.contains(&key) || SCOPE.contains(&key);
    match (a, b) {
        (Value::Dict(x), Value::Dict(y)) => {
            let x_count = x.keys().filter(|k| limits(k)).count();
            let y_count = y.keys().filter(|k| limits(k)).count();
            x_count == y_count
                && x.iter().filter(|(k, _)| limits(k)).all(|(k, v)| y.get(k).is_some_and(|o| same(v, o)))
        }
        _ => same(a, b),
    }
}

/// One object schema that takes the values which every one of `objects` takes, or the reason why there is none.
fn merge_objects(objects: &[Dict]) -> Result<Dict, String> {
    for object in objects {
        let other = VALUE
            .iter()
            .chain(&REFUSED)
            .chain(&SCOPE)
            .find(|k| !OBJECT_KEYWORDS.contains(k) && object.contains_key(**k));
        if let Some(keyword) = other {
            return Err(format!("a branch has {keyword}: only object schemas merge"));
        }
        if object.get("type").is_some_and(|declared| declared.as_str() != Some("object")) {
            return Err("a branch is not an object schema".into());
        }
    }
    let declares = |keyword: &str| objects.iter().any(|object| object.contains_key(keyword));
    if !declares("type") && !declares("properties") {
        return Err("no branch describes an object".into());
    }
    let mut out = Dict::new();
    if declares("type") {
        out.insert("type".into(), Value::str("object"));
    }
    let properties = merge_properties(objects)?;
    let extra = merge_additional(objects, &properties)?;
    if declares("properties") {
        out.insert("properties".into(), Value::Dict(properties));
    }
    if declares("required") {
        out.insert("required".into(), merge_required(objects)?);
    }
    if let Some(extra) = extra {
        out.insert("additionalProperties".into(), extra);
    }
    Ok(out)
}

fn merge_properties(objects: &[Dict]) -> Result<Dict, String> {
    let mut properties = Dict::new();
    for value in objects.iter().filter_map(|object| object.get("properties")) {
        let Value::Dict(own) = value else { return Err("properties is not an object".into()) };
        for (name, schema) in own {
            match properties.get(name) {
                Some(seen) if takes_every_value(schema) || same_schema(seen, schema) => {}
                Some(seen) if !takes_every_value(seen) => {
                    return Err(format!("two branches have different schemas for the property {name}"));
                }
                _ => {
                    properties.insert(name.clone(), schema.clone());
                }
            }
        }
    }
    Ok(properties)
}

fn merge_required(objects: &[Dict]) -> Result<Value, String> {
    let (mut seen, mut names) = (HashSet::new(), vec![]);
    for value in objects.iter().filter_map(|object| object.get("required")) {
        for name in value.as_list().ok_or("required is not a list")? {
            if seen.insert(name.as_str().ok_or("required has an item that is not text")?) {
                names.push(name.clone());
            }
        }
    }
    Ok(Value::List(names))
}

/// The additionalProperties of the merged object. A branch applies its own rule to each property that only another
/// branch declares, and one object schema cannot say that.
fn merge_additional(objects: &[Dict], properties: &Dict) -> Result<Option<Value>, String> {
    let mut rule: Option<&Value> = None;
    for object in objects {
        let Some(own) = object.get("additionalProperties").filter(|own| !takes_every_value(own)) else { continue };
        let declared = object.get("properties").and_then(Value::as_dict);
        if properties.keys().any(|name| !declared.is_some_and(|d| d.contains_key(name))) {
            return Err("additionalProperties of a branch limits a property of another branch".into());
        }
        if rule.is_some_and(|seen| !same_schema(seen, own)) {
            return Err("two branches have different additionalProperties".into());
        }
        rule = Some(own);
    }
    let open = rule.is_none() && objects.iter().all(|object| object.contains_key("additionalProperties"));
    Ok(rule.cloned().or(open.then_some(Value::Bool(true))))
}

/// JSON types as bits. An integer is also a number.
const ANY: u8 = 0x7F;
const OBJECT: u8 = 1;
const INTEGER: u8 = 2;
const FRACTION: u8 = 4;

fn type_bits(name: &str) -> u8 {
    match name {
        "object" => OBJECT,
        "integer" => INTEGER,
        "number" => INTEGER | FRACTION,
        "string" => 8,
        "boolean" => 16,
        "null" => 32,
        "array" => 64,
        _ => ANY,
    }
}

/// The type of a literal, and a text that two equal literals share. None: the server does not compare the literal.
fn literal(value: &Value) -> (u8, Option<String>) {
    match value {
        Value::Null => (type_bits("null"), Some("null".into())),
        Value::Bool(b) => (type_bits("boolean"), Some(b.to_string())),
        Value::Str(text) => (type_bits("string"), Some(format!("s{text}"))),
        Value::List(_) => (type_bits("array"), None),
        Value::Dict(_) => (OBJECT, None),
        // Two integers can share one float64. Then the branches count as equal, which refuses the schema.
        number => match crate::pyval::as_f64(Some(number)) {
            Some(n) => (if n.fract() == 0.0 { INTEGER } else { FRACTION }, Some(format!("n{:?}", n + 0.0))),
            None => (INTEGER | FRACTION, None),
        },
    }
}

/// What the server knows of the values that a schema takes.
struct Shape {
    types: u8,
    /// All the values, when there is a finite list of them.
    values: Option<HashSet<String>>,
    /// The names that an object must have.
    required: HashMap<String, Shape>,
    /// The only names that an object can have.
    closed: Option<HashSet<String>>,
}

impl Shape {
    fn of(types: u8, values: Option<HashSet<String>>) -> Shape {
        Shape { types, values, required: HashMap::new(), closed: None }
    }

    fn literals(items: &[Value]) -> Shape {
        let known: Vec<_> = items.iter().map(literal).collect();
        Shape::of(
            known.iter().fold(0, |types, (own, _)| types | own),
            known.into_iter().map(|(_, text)| text).collect(),
        )
    }

    /// True when no value matches both schemas.
    fn disjoint(&self, other: &Shape) -> bool {
        let shared = self.types & other.types;
        if shared == 0 {
            return true;
        }
        if let (Some(a), Some(b)) = (&self.values, &other.values) {
            return a.is_disjoint(b);
        }
        let differ = |(name, own): (&String, &Shape)| other.required.get(name).is_some_and(|x| own.disjoint(x));
        shared == OBJECT && (self.required.iter().any(differ) || self.forbids(other) || other.forbids(self))
    }

    fn forbids(&self, other: &Shape) -> bool {
        self.closed.as_ref().is_some_and(|names| other.required.keys().any(|name| !names.contains(name)))
    }
}

struct Rewrite<'a> {
    root: &'a Value,
    field: &'a str,
    work: usize,
    bytes: usize,
}

impl Rewrite<'_> {
    fn charge(&mut self, nodes: usize) -> Result<(), ApiError> {
        self.work += nodes;
        if self.work > MAX_GRAMMAR_SCHEMA_WORK as usize {
            let what = "schema nodes to rewrite allOf and oneOf";
            return Err(over("MAX_GRAMMAR_SCHEMA_WORK", MAX_GRAMMAR_SCHEMA_WORK, self.field, what));
        }
        Ok(())
    }

    /// Cap cumulative copied bytes during canonicalization so an allOf DAG cannot amplify RAM.
    fn charge_bytes(&mut self, add: usize) -> Result<(), ApiError> {
        self.bytes = self.bytes.saturating_add(add);
        if self.bytes > super::MAX_SPEC_BYTES {
            let what = "bytes to rewrite allOf and oneOf";
            return Err(over("MAX_SPEC_BYTES", super::MAX_SPEC_BYTES, self.field, what));
        }
        Ok(())
    }

    fn charge_value(&mut self, value: &Value) -> Result<(), ApiError> {
        let (nodes, bytes) = measure(value);
        self.charge(nodes)?;
        self.charge_bytes(bytes)
    }

    fn node(&mut self, schema: &Value, path: &mut Path, depth: usize) -> Result<Value, ApiError> {
        self.charge(1)?;
        if depth > MAX_SCHEMA_DEPTH {
            return Err(over("MAX_SCHEMA_DEPTH", MAX_SCHEMA_DEPTH, self.field, "nesting levels"));
        }
        match schema {
            Value::Dict(d) if d.contains_key("allOf") => self.all_of(d, path, depth),
            Value::Dict(d) if d.contains_key("oneOf") => self.one_of(d, path, depth),
            Value::Dict(d) => self.fields(d, "", path, depth).map(Value::Dict),
            other => {
                let (nodes, bytes) = measure(other);
                self.charge(nodes.saturating_sub(1))?;
                self.charge_bytes(bytes)?;
                Ok(other.clone())
            }
        }
    }

    /// The rewritten schema at `path` + `parts`.
    fn child(&mut self, schema: &Value, path: &mut Path, parts: &[&str], depth: usize) -> Result<Value, ApiError> {
        path.below(parts, |path| self.node(schema, path, depth + 1))
    }

    /// The fields of a node without `skip`, each schema in them rewritten.
    fn fields(&mut self, d: &Dict, skip: &str, path: &mut Path, depth: usize) -> Result<Dict, ApiError> {
        self.charge_bytes(2)?;
        let mut out = Dict::with_capacity(d.len());
        for (key, value) in d.iter().filter(|(key, _)| *key != skip) {
            self.charge_bytes(key.len().saturating_add(4))?;
            let name = key.as_str();
            let new = match value {
                Value::Dict(children) if SCHEMA_MAPS.contains(&name) => {
                    self.charge_bytes(2)?;
                    let mut map = Dict::with_capacity(children.len());
                    for (part, child) in children {
                        self.charge_bytes(part.len().saturating_add(4))?;
                        map.insert(part.clone(), self.child(child, path, &[name, part], depth)?);
                    }
                    Value::Dict(map)
                }
                Value::List(children) if SCHEMA_LISTS.contains(&name) => {
                    self.charge_bytes(children.len().saturating_add(2))?;
                    Value::List(self.list(children, name, path, depth)?)
                }
                _ if SCHEMA_ONE.contains(&name) => self.child(value, path, &[name], depth)?,
                _ => {
                    self.charge_value(value)?;
                    value.clone()
                }
            };
            out.insert(key.clone(), new);
        }
        Ok(out)
    }

    fn list(&mut self, items: &[Value], key: &str, path: &mut Path, depth: usize) -> Result<Vec<Value>, ApiError> {
        items.iter().enumerate().map(|(i, item)| self.child(item, path, &[key, &i.to_string()], depth)).collect()
    }

    /// The branches of a combinator, after the checks that need no work on them.
    fn branches<'d>(&self, d: &'d Dict, keyword: &str, path: &Path) -> Result<&'d [Value], ApiError> {
        check_branches(d, keyword, self.field)?;
        if let Some(other) = REFUSED.iter().find(|key| **key != keyword && d.contains_key(**key)) {
            return Err(refuse(other, path, &format!("beside {keyword}")));
        }
        match d.get(keyword).and_then(Value::as_list) {
            Some(items) if !items.is_empty() => Ok(items),
            _ => Err(refuse(keyword, path, "not a nonempty list")),
        }
    }

    fn all_of(&mut self, d: &Dict, path: &mut Path, depth: usize) -> Result<Value, ApiError> {
        let branches = self.branches(d, "allOf", path)?;
        let mut outer = self.fields(d, "allOf", path, depth)?;
        let mut parts = vec![];
        for branch in self.list(branches, "allOf", path, depth)? {
            match branch {
                Value::Bool(false) => return Ok(Value::Bool(false)),
                branch if takes_every_value(&branch) => {}
                Value::Dict(part) => parts.push(part),
                _ => return Err(refuse("allOf", path, "a branch is not a schema")),
            }
        }
        let first = d.keys().find(|key| *key == "allOf" || VALUE.contains(&key.as_str()));
        let mut own = Dict::new();
        for key in VALUE {
            if let Some(value) = outer.get(key) {
                self.charge_bytes(key.len().saturating_add(4))?;
                self.charge_bytes(measure(value).1)?;
                own.insert(key.to_string(), value.clone());
            }
        }
        if own.is_empty() && parts.len() == 1 {
            return lone_branch("allOf", parts.remove(0), outer, path);
        }
        if parts.is_empty() && !own.is_empty() {
            return Ok(Value::Dict(outer));
        }
        let mut objects = vec![];
        for part in parts {
            objects.push(self.referent("allOf", part, path, depth)?);
        }
        if !own.is_empty() {
            // The order of the parameters in a call is the order of the document.
            let at = if first.is_some_and(|key| key == "allOf") { objects.len() } else { 0 };
            objects.insert(at, own);
        }
        let merged = merge_objects(&objects).map_err(|why| refuse("allOf", path, &why))?;
        outer.retain(|key, _| !VALUE.contains(&key.as_str()));
        outer.extend(merged);
        Ok(Value::Dict(outer))
    }

    fn one_of(&mut self, d: &Dict, path: &mut Path, depth: usize) -> Result<Value, ApiError> {
        let branches = self.branches(d, "oneOf", path)?;
        if let Some(other) = VALUE.iter().find(|key| d.contains_key(**key)) {
            return Err(refuse("oneOf", path, &format!("beside {other}")));
        }
        let mut outer = self.fields(d, "oneOf", path, depth)?;
        let mut branches = self.list(branches, "oneOf", path, depth)?;
        branches.retain(|branch| !matches!(branch, Value::Bool(false)));
        if branches.is_empty() {
            return Ok(Value::Bool(false));
        }
        if branches.len() == 1 {
            return match branches.remove(0) {
                Value::Dict(part) => lone_branch("oneOf", part, outer, path),
                _ => Err(refuse("oneOf", path, "the branch does not name a type")),
            };
        }
        let mut shapes: Vec<Shape> = vec![];
        for branch in &branches {
            let shape = self.shape(branch, true, path, depth + 1)?;
            if !shapes.iter().all(|seen| seen.disjoint(&shape)) {
                return Err(refuse("oneOf", path, "branches are not provably disjoint"));
            }
            shapes.push(shape);
        }
        outer.insert("anyOf".into(), Value::List(branches));
        Ok(Value::Dict(outer))
    }

    /// The schema that a branch names through `$ref`, or the branch.
    fn referent(&mut self, keyword: &str, branch: Dict, path: &Path, depth: usize) -> Result<Dict, ApiError> {
        let mut branch = branch;
        for _ in 0..=MAX_REFERENCE_CHAIN {
            let Some(reference) = branch.get("$ref") else { return Ok(branch) };
            if let Some(other) = VALUE.iter().find(|key| **key != "$ref" && branch.contains_key(**key)) {
                return Err(refuse(other, path, "beside $ref"));
            }
            let reference = reference.as_str().filter(|r| r.starts_with("#/")).unwrap_or_default();
            let mut place = Path::of_reference(reference);
            let target = match ref_tokens(reference).collect::<Vec<_>>().as_slice() {
                [map, name] if SCOPE[..2].contains(&map.as_str()) => self.root.get(map).and_then(|defs| defs.get(name)),
                _ => None,
            };
            let Some(target) = target else {
                return Err(refuse(keyword, path, "a branch has a $ref that names no definition"));
            };
            branch = match self.node(target, &mut place, depth + 1)? {
                Value::Dict(d) => d,
                Value::Bool(true) => Dict::new(),
                _ => return Err(refuse(keyword, path, "a branch takes no value")),
            };
        }
        Err(over("MAX_REFERENCE_CHAIN", MAX_REFERENCE_CHAIN, self.field, "reference chain depth"))
    }

    /// The shape of a rewritten schema. `names`: also read the properties of an object.
    fn shape(&mut self, schema: &Value, names: bool, path: &Path, depth: usize) -> Result<Shape, ApiError> {
        let Value::Dict(d) = schema else { return Ok(Shape::of(ANY, None)) };
        self.charge(1)?;
        let d = if d.contains_key("$ref") {
            self.charge_bytes(measure(schema).1)?;
            Cow::Owned(self.referent("oneOf", d.clone(), path, depth)?)
        } else {
            Cow::Borrowed(d)
        };
        if let Some(value) = d.get("const") {
            self.charge_value(value)?;
            return Ok(Shape::literals(std::slice::from_ref(value)));
        }
        if let Some(values @ Value::List(items)) = d.get("enum") {
            self.charge_value(values)?;
            return Ok(Shape::literals(items));
        }
        if let Some(Value::List(branches)) = d.get("anyOf") {
            let (mut types, mut values) = (0, Some(HashSet::new()));
            for branch in branches {
                let own = self.shape(branch, false, path, depth + 1)?;
                types |= own.types;
                // Reuse the larger set instead of rehashing every earlier branch on each union.
                values = values.zip(own.values).map(|(mut all, mut more)| {
                    if all.len() < more.len() {
                        std::mem::swap(&mut all, &mut more);
                    }
                    all.extend(more);
                    all
                });
            }
            return Ok(Shape::of(types, values));
        }
        let types = match d.get("type") {
            Some(Value::Str(name)) => type_bits(name),
            Some(Value::List(items)) => items.iter().fold(0, |bits, t| bits | t.as_str().map_or(ANY, type_bits)),
            _ => ANY,
        };
        let mut shape = Shape::of(types, None);
        if names && types & OBJECT != 0 {
            let properties = d.get("properties").and_then(Value::as_dict);
            for name in d.get("required").and_then(Value::as_list).unwrap_or_default().iter().filter_map(Value::as_str)
            {
                if shape.required.contains_key(name) {
                    continue;
                }
                let own = match properties.and_then(|all| all.get(name)) {
                    Some(property) => self.shape(property, false, path, depth + 1)?,
                    None => Shape::of(ANY, None),
                };
                shape.required.insert(name.to_string(), own);
            }
            if matches!(d.get("additionalProperties"), Some(Value::Bool(false))) {
                shape.closed = Some(properties.into_iter().flat_map(Dict::keys).cloned().collect());
            }
        }
        Ok(shape)
    }
}

/// The one branch of a combinator with the annotations of the node around it.
fn lone_branch(keyword: &str, branch: Dict, outer: Dict, path: &Path) -> Result<Value, ApiError> {
    if let Some(scope) = SCOPE.iter().find(|key| branch.contains_key(**key)) {
        return Err(refuse(keyword, path, &format!("a branch has {scope}")));
    }
    if !["$ref", "type", "anyOf", "properties"].iter().any(|key| branch.contains_key(*key)) {
        return Err(refuse(keyword, path, "the branch does not name a type"));
    }
    let mut out = outer;
    for (key, value) in branch {
        out.entry(key).or_insert(value);
    }
    Ok(Value::Dict(out))
}

#[cfg(test)]
mod tests {
    use crate::error::ApiError;
    use crate::structured::testing::{answer_request, chat_form, spec, strict_tool, v};
    use crucible_chat::pyjson::dumps;
    use crucible_chat::tools::schema::{matches, WorkBudget};
    use crucible_chat::value::py_eq;
    use crucible_chat::{Dict, Value};
    use proptest::prelude::*;

    const FORMS: [Option<&str>; 4] = [None, Some("hy4"), Some("deepseekv41"), Some("nemochonk")];

    fn call(parameters: &Value, form: Option<&str>) -> Result<Option<Value>, ApiError> {
        chat_form(&Value::Dict(crate::dict! {"tools" => strict_tool(parameters), "tool_choice" => "required"}), form)
    }

    /// The answer grammar and the four call grammars of `left` equal those of `right`.
    fn same_grammar(left: &str, right: &str) {
        let (left, right) = (v(left), v(right));
        let grammar = |result: Result<Option<Value>, ApiError>| {
            spec(&result.unwrap_or_else(|e| panic!("{left:?}: {}", e.message)))
        };
        let equal = |a: Value, b: Value| assert!(py_eq(&a, &b), "{}\n{}", dumps(&a), dumps(&b));
        equal(grammar(answer_request(&left)), grammar(answer_request(&right)));
        for form in FORMS {
            equal(grammar(call(&left, form)), grammar(call(&right, form)));
        }
    }

    /// Both paths refuse the schema with this code; the message holds each text.
    fn refused(schema: &str, code: &str, texts: &[&str]) {
        let schema = v(schema);
        let results = std::iter::once(("response_format", answer_request(&schema)))
            .chain(FORMS.map(|form| ("tools", call(&schema, form))));
        for (param, result) in results {
            let error = result.expect_err("a refusal");
            assert_eq!(
                (error.status, error.code.as_deref(), error.param.as_deref()),
                (400, Some(code), Some(param)),
                "{schema:?}: {}",
                error.message
            );
            for text in texts {
                assert!(error.message.contains(text), "{schema:?}: {text}: {}", error.message);
            }
        }
    }

    #[test]
    fn finite_values_check_references_in_not_and_tuple_items() {
        let template = r##"{"$defs":{"A":{"oneOf":[{"type":"string"},{"type":"integer"}]},"B":true},
            "type":"object","properties":{"x":RULE},"const":{"x":EXAMPLE}}"##;
        let reference = r##"{"$ref":"#/$defs/A/oneOf/0"}"##;
        for (rule, example) in [
            (r#"{"not":REF}"#, r#""hello""#),
            (r#"{"type":"array","items":[REF]}"#, r#"["hello"]"#),
            (r#"{"type":"array","items":[],"additionalItems":REF}"#, r#"["hello"]"#),
        ] {
            let schema = template.replace("RULE", &rule.replace("REF", reference)).replace("EXAMPLE", example);
            refused(&schema, "constraint_keyword", &["$ref"]);
            let preserved = v(&schema.replace("#/$defs/A/oneOf/0", "#/$defs/B"));
            assert!(super::canonicalize(&preserved, "tools").is_ok());
        }
    }

    #[test]
    fn merging_properties_preserves_nested_definitions() {
        let schema = r##"{"$defs":{"A":{
            "allOf":[{"properties":{"x":{"type":"string","$defs":{"sub":{"type":"integer"}}}}}],
            "properties":{"x":{"type":"string","$defs":{"sub":{"type":"string"}}}}}},
            "type":"object","properties":{"y":{"$ref":"#/$defs/A/properties/x/$defs/sub"}},
            "required":["y"],"additionalProperties":false}"##;
        for name in ["$defs", "definitions"] {
            let differing = schema.replace("$defs", name);
            refused(&differing, "constraint_keyword", &["allOf", "property x"]);
            let identical = v(&differing.replace("integer", "string"));
            assert!(answer_request(&identical).is_ok());
        }
    }

    #[test]
    fn rewritten_references_require_a_local_pointer() {
        let template = r##"{"allOf":[{"type":"object"}],"$defs":{"a/b~":true},
            "properties":{"x":{"$ref":"PREFIX$defs/a~1b~0"}}}"##;
        let local = v(&template.replace("PREFIX", "#/"));
        assert!(super::canonicalize(&local, "tools").is_ok());
        let schema = v(&template.replace("PREFIX", "xx"));
        let error = super::canonicalize(&schema, "tools").unwrap_err();
        assert_eq!(error.code.as_deref(), Some("constraint_keyword"));
        assert!(error.message.contains("$ref"));
    }

    #[test]
    fn each_pointer_segment_counts_toward_the_rewrite_limit() {
        let schema = |depth| {
            let target = (0..depth).fold("true".to_string(), |inner, _| format!(r#"{{"items":{inner}}}"#));
            let path = "/items".repeat(depth);
            let properties = (0..512)
                .map(|i| format!(r##""p{i}":{{"$ref":"#/$defs/A{path}"}}"##))
                .collect::<Vec<_>>()
                .join(",");
            v(&format!(r#"{{"$defs":{{"A":{target}}},"allOf":[{{"type":"object"}}],"properties":{{{properties}}}}}"#))
        };
        assert!(super::canonicalize(&schema(14), "tools").is_ok());
        let error = super::canonicalize(&schema(30), "tools").unwrap_err();
        assert_eq!(error.code.as_deref(), Some("constraint_limit"));
        assert!(error.message.contains("MAX_GRAMMAR_SCHEMA_WORK"));
    }

    #[test]
    fn tuple_elements_are_schemas_but_the_list_is_not() {
        let template = r##"{"type":"object","properties":{"x":{"$ref":"#/$defs/A/itemsINDEX"}},
            "$defs":{"A":{"items":[true]},"B":{"allOf":[{"type":"integer"}]}}}"##;
        let element = v(&template.replace("INDEX", "/0"));
        assert!(super::canonicalize(&element, "tools").is_ok());
        let list = v(&template.replace("INDEX", ""));
        let error = super::canonicalize(&list, "tools").unwrap_err();
        assert_eq!(error.code.as_deref(), Some("constraint_keyword"));
    }

    #[test]
    fn references_into_rewritten_branches_are_refused_before_use() {
        for (keyword, other) in [("oneOf", r#", {"type": "integer"}"#), ("allOf", "")] {
            let root = format!(
                r##"{{"$defs": {{"A": {{"{keyword}": [{{"type": "object", "properties": {{}}}}{other}]}}}},
                "$ref": "#/$defs/A/{keyword}/0"}}"##
            );
            refused(&root, "constraint_keyword", &["$ref"]);
            for finite in [r#""const": {"x": "hello"}"#, r#""enum": [{"x": "hello"}]"#] {
                let schema = format!(
                    r##"{{"$defs": {{"A": {{"{keyword}": [{{"type": "string"}}{other}]}}}},
                    "type": "object", "properties": {{"x": {{"$ref": "#/$defs/A/{keyword}/0"}}}}, {finite}}}"##
                );
                refused(&schema, "constraint_keyword", &["$ref"]);
            }
        }
    }

    #[test]
    fn literal_data_cannot_supply_a_reference_target_after_a_rewrite() {
        let schema = r##"{"type": "object", "properties": {"x": {"$ref": "#/$defs/B/const"}},
            "const": {"x": {"y": "hello"}},
            "$defs": {"A": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
                      "B": {"const": {"type": "object", "properties": {"y": {"$ref": "#/$defs/A/oneOf/0"}}}}}}"##;
        refused(schema, "constraint_keyword", &["$ref"]);
    }

    #[test]
    fn merging_objects_cannot_narrow_the_target_of_a_reference() {
        let schema = r##"{"type": "object", "properties": {"y": {"$ref": "#/$defs/A/anyOf/0/properties/x"}},
            "$defs": {"A": {"anyOf": [
                {"properties": {"x": ORIGINAL}, "allOf": [{"properties": {"x": {"type": "string"}}}]},
                {"type": "integer"}
            ]}}}"##;
        for original in ["true", "{}"] {
            refused(&schema.replace("ORIGINAL", original), "constraint_keyword", &["narrows", "$ref"]);
        }
    }

    #[test]
    fn a_reference_through_any_of_survives_a_merge_that_preserves_its_target() {
        let schema = r##"{"type": "object", "properties": {"y": {"$ref": "#/$defs/oneOf/anyOf/0/properties/x"}},
            "$defs": {"oneOf": {"anyOf": [BRANCH, {"type": "integer"}]}}}"##;
        same_grammar(
            &schema.replace("BRANCH", r#"{"properties": {"x": {"type": "string"}}, "allOf": [{"required": ["x"]}]}"#),
            &schema.replace("BRANCH", r#"{"properties": {"x": {"type": "string"}}, "required": ["x"]}"#),
        );
    }

    #[test]
    fn one_branch_wrappers_are_the_branch_with_the_outer_annotations() {
        for keyword in ["allOf", "oneOf"] {
            same_grammar(
                &format!(
                    r##"{{"type": "object", "properties": {{
                    "unit": {{"{keyword}": [{{"$ref": "#/$defs/Unit"}}], "description": "The unit.", "default": "c"}},
                    "days": {{"title": "Days", "{keyword}": [{{"type": "integer", "minimum": 1}}]}}}},
                    "required": ["unit", "days"], "additionalProperties": false,
                    "$defs": {{"Unit": {{"type": "string", "enum": ["c", "f"]}}}}}}"##
                ),
                r##"{"type": "object", "properties": {
                "unit": {"description": "The unit.", "default": "c", "$ref": "#/$defs/Unit"},
                "days": {"title": "Days", "type": "integer", "minimum": 1}},
                "required": ["unit", "days"], "additionalProperties": false,
                "$defs": {"Unit": {"type": "string", "enum": ["c", "f"]}}}"##,
            );
        }
    }

    #[test]
    fn an_all_of_of_objects_is_one_object() {
        same_grammar(
            r##"{"allOf": [
                {"$ref": "#/$defs/Base"},
                {"type": "object", "properties": {"id": {"type": "integer"}, "path": {"type": "array", "items": {"type": "number"}}},
                 "required": ["path", "id"]},
                {}, true],
             "$defs": {"Base": {"title": "Base", "type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}}"##,
            r##"{"type": "object",
             "properties": {"id": {"type": "integer"}, "path": {"type": "array", "items": {"type": "number"}}},
             "required": ["id", "path"],
             "$defs": {"Base": {"title": "Base", "type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}}"##,
        );
        // The keywords beside allOf are one more branch, at their place in the document.
        same_grammar(
            r#"{"type": "object", "properties": {"b": {"type": "boolean"}}, "required": ["b"],
            "allOf": [{"properties": {"a": {"type": "null"}}, "required": ["a", "b"]}]}"#,
            r#"{"type": "object", "properties": {"b": {"type": "boolean"}, "a": {"type": "null"}}, "required": ["b", "a"]}"#,
        );
        // A closed branch that declares every property of the others closes the object.
        same_grammar(
            r#"{"allOf": [
            {"type": "object", "properties": {"a": {"type": "null"}, "b": {"type": "null"}}, "additionalProperties": false},
            {"type": "object", "properties": {"a": {}}, "required": ["a"]}]}"#,
            r#"{"type": "object", "properties": {"a": {"type": "null"}, "b": {"type": "null"}}, "required": ["a"],
            "additionalProperties": false}"#,
        );
    }

    #[test]
    fn other_all_of_forms_name_the_keyword_and_the_place() {
        let at_x = |node: &str| {
            format!(
                r##"{{"type": "object", "properties": {{"x/y": {node}}}, "required": ["x/y"],
        "$defs": {{"Int": {{"type": "integer"}}}}}}"##
            )
        };
        let closed = r#"{"type": "object", "properties": {"a": {"type": "null"}}, "additionalProperties": false}"#;
        for node in [
            r#"{"allOf": [{}, {}]}"#.to_string(),
            r#"{"allOf": [{"type": "integer"}, {"minimum": 3}]}"#.into(),
            r#"{"allOf": [{"type": "object", "properties": {}}, {"type": "array", "items": true}]}"#.into(),
            r##"{"type": "object", "allOf": [{"$ref": "#/$defs/Int"}]}"##.into(),
            r#"{"allOf": [{"type": "object", "properties": {"a": {"type": "integer"}}},
                      {"type": "object", "properties": {"a": {"type": "number"}}}]}"#
                .into(),
            r#"{"allOf": [{"type": "object", "properties": {"a": {"const": 1}}},
                      {"type": "object", "properties": {"a": {"const": true}}}]}"#
                .into(),
            r#"{"allOf": [{"type": "object", "properties": {}}, {"type": "object", "maxProperties": 1}]}"#.into(),
            format!(r#"{{"allOf": [{closed}, {{"type": "object", "properties": {{"b": {{"type": "null"}}}}}}]}}"#),
            r#"{"allOf": [{"type": "object", "properties": {"a": {"type": "null"}}}],
            "type": "object", "properties": {"b": {}}, "additionalProperties": false}"#
                .into(),
        ] {
            refused(&at_x(&node), "constraint_keyword", &["allOf", "#/properties/x~1y"]);
        }
    }

    #[test]
    fn a_one_of_with_disjoint_branches_is_an_any_of() {
        let wrap = |keyword: &str, branches: &str| {
            format!(
                r##"{{"type": "object", "properties": {{"x": {{"description": "One.", "{keyword}": {branches}}}}}, "required": ["x"],
                "$defs": {{"Cat": {{"type": "object", "properties": {{"kind": {{"const": "cat"}}, "lives": {{"type": "integer"}}}},
                                  "required": ["kind", "lives"]}},
                          "Dog": {{"type": "object", "properties": {{"kind": {{"enum": ["dog", "hound"]}}}}, "required": ["kind"]}}}}}}"##
            )
        };
        for branches in [
            r#"[{"type": "integer"}, {"type": "null"}, {"type": "array", "items": {"type": "integer"}}]"#,
            r#"[{"const": "a", "title": "A"}, {"const": "b", "title": "B"}, {"enum": [1, 2]}]"#,
            r#"[{"const": 1}, {"const": true}, {"type": "null"}]"#,
            r##"[{"$ref": "#/$defs/Cat"}, {"$ref": "#/$defs/Dog"}, {"type": "null"}]"##,
            // An object that needs a is no closed object without a.
            r#"[{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false},
            {"type": "object", "properties": {"b": {"type": "integer"}}, "required": ["b"], "additionalProperties": false}]"#,
        ] {
            same_grammar(&wrap("oneOf", branches), &wrap("anyOf", branches));
        }
    }

    #[test]
    fn a_one_of_with_branches_that_can_overlap_is_refused_by_place() {
        for node in [
            r#"{"oneOf": [{"type": "integer"}, {"type": "number"}]}"#,
            r#"{"oneOf": [{"type": "number"}, {"const": 1}]}"#,
            r#"{"oneOf": [{"const": 1}, {"const": 1.0}]}"#,
            r#"{"oneOf": [{"enum": ["a", "b"]}, {"enum": ["b", "c"]}]}"#,
            r#"{"oneOf": [{}, {"type": "null"}]}"#,
            // Without type the first branch takes every value that is not an object.
            r#"{"oneOf": [{"properties": {"a": {"type": "integer"}}, "required": ["a"]}, {"type": "null"}]}"#,
            r#"{"oneOf": [{"type": "object", "properties": {"a": {"const": 1}}, "required": ["a"]},
                      {"type": "object", "properties": {"a": {"const": 2}}}]}"#,
            r#"{"oneOf": [{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
                      {"type": "object", "properties": {"b": {"type": "integer"}}, "required": ["b"]}]}"#,
            r#"{"type": "integer", "oneOf": [{"type": "integer"}]}"#,
        ] {
            let schema = format!(
                r#"{{"type": "object", "properties": {{"x": {{"type": "array", "items": {node}}}}}, "required": ["x"]}}"#
            );
            refused(&schema, "constraint_keyword", &["oneOf", "#/properties/x/items"]);
        }
    }

    #[test]
    fn a_combinator_with_no_branch_is_no_schema() {
        for keyword in ["allOf", "oneOf"] {
            let schema =
                v(&format!(r#"{{"type": "object", "properties": {{"x": {{"{keyword}": []}}}}, "required": ["x"]}}"#));
            assert_eq!(answer_request(&schema).unwrap_err().status, 400);
            assert_eq!(call(&schema, None).unwrap_err().status, 400);
        }
    }

    #[test]
    fn literal_data_and_property_names_are_not_keywords() {
        let schema =
            v(r#"{"type": "object", "properties": {"allOf": {"type": "integer"}, "oneOf": {"const": {"allOf": [1]}}},
        "required": ["allOf"], "additionalProperties": false}"#);
        let grammar = spec(&answer_request(&schema).unwrap());
        assert!(grammar.get("properties").unwrap().get("allOf").is_some());
    }

    #[test]
    fn rewrites_stay_inside_the_grammar_limits() {
        for keyword in ["allOf", "oneOf"] {
            let branches = vec![r#"{"type": "null"}"#; 257].join(",");
            refused(
                &format!(r#"{{"type": "object", "properties": {{"x": {{"{keyword}": [{branches}]}}}}}}"#),
                "constraint_limit",
                &["MAX_ANYOF_BRANCHES"],
            );
        }
        // Each definition merges the next one 32 times: with no limit on the work this test does not end.
        let mut defs: Vec<String> = (0..6)
            .map(|i| {
                let next = format!(r##"{{"$ref": "#/$defs/d{}"}}"##, i + 1);
                format!(r#""d{i}": {{"allOf": [{}]}}"#, vec![next; 32].join(","))
            })
            .collect();
        defs.push(r#""d6": {"type": "object", "properties": {"a": {"type": "integer"}}}"#.into());
        let error =
            answer_request(&v(&format!(r##"{{"$ref": "#/$defs/d0", "$defs": {{{}}}}}"##, defs.join(",")))).unwrap_err();
        assert_eq!((error.status, error.code.as_deref()), (400, Some("constraint_limit")), "{}", error.message);
    }

    fn leaf() -> impl Strategy<Value = &'static str> {
        prop::sample::select(vec![
            r#"{"type": "integer"}"#,
            r#"{"type": "string"}"#,
            r#"{"const": 1}"#,
            r#"{"enum": ["a", 1]}"#,
            "{}",
            r#"{"type": "null"}"#,
            r#"{"type": ["string", "null"]}"#,
            r#"{"type": "number"}"#,
        ])
    }

    fn object() -> impl Strategy<Value = String> {
        (
            prop::collection::btree_map(prop::sample::select(vec!["a", "b", "c"]), leaf(), 0..3),
            any::<[bool; 3]>(),
            any::<bool>(),
        )
            .prop_map(|(properties, required, closed)| {
                let names: Vec<_> =
                    properties.keys().zip(required).filter(|(_, r)| *r).map(|(k, _)| format!("\"{k}\"")).collect();
                let properties: Vec<_> = properties.iter().map(|(k, s)| format!("\"{k}\": {s}")).collect();
                let closed = if closed { r#", "additionalProperties": false"# } else { "" };
                format!(
                    r#"{{"type": "object", "properties": {{{}}}, "required": [{}]{closed}}}"#,
                    properties.join(","),
                    names.join(",")
                )
            })
    }

    fn branch() -> impl Strategy<Value = String> {
        prop_oneof![object(), leaf().prop_map(str::to_string)]
    }

    #[test]
    fn all_of_dag_amplification_fails_closed_within_byte_budget() {
        // ~515 KiB input whose 2-level allOf DAG would amplify to >600 MiB without a cumulative byte budget.
        let blob = "x".repeat(32 * 1024);
        let props: Vec<String> = (0..16)
            .map(|i| format!(r#""p{i}":{{"type":"string","description":"{blob}"}}"#))
            .collect();
        let leaf = format!(r#"{{"type":"object","properties":{{{}}}}}"#, props.join(","));
        let mid_refs = vec![r##"{"$ref":"#/$defs/leaf"}"##; 16].join(",");
        let root_refs = vec![r##"{"$ref":"#/$defs/mid"}"##; 80].join(",");
        let schema = v(&format!(
            r#"{{"$defs":{{"leaf":{leaf},"mid":{{"allOf":[{mid_refs}]}}}},"allOf":[{root_refs}]}}"#
        ));
        let error = answer_request(&schema).expect_err("2-level allOf DAG must hit byte limit");
        assert_eq!((error.status, error.code.as_deref()), (400, Some("constraint_limit")), "{}", error.message);
    }

    #[test]
    fn all_of_dag_with_big_integers_fails_closed_within_byte_budget() {
        let big = "9".repeat(4300);
        let examples = vec![big.as_str(); 40].join(",");
        let leaf = format!(r#"{{"type":"object","properties":{{"a":{{"type":"string"}}}},"examples":[{examples}]}}"#);
        let mid_refs = vec![r##"{"$ref":"#/$defs/leaf"}"##; 16].join(",");
        let root_refs = vec![r##"{"$ref":"#/$defs/mid"}"##; 16].join(",");
        let schema = v(&format!(
            r#"{{"$defs":{{"leaf":{leaf},"mid":{{"allOf":[{mid_refs}]}}}},"allOf":[{root_refs}]}}"#
        ));
        let error = answer_request(&schema).expect_err("2-level allOf DAG with Value::Big must hit byte limit");
        assert_eq!((error.status, error.code.as_deref()), (400, Some("constraint_limit")), "{}", error.message);
        assert!(error.message.contains("MAX_SPEC_BYTES"), "{}", error.message);
    }

    #[test]
    fn nested_one_of_charges_each_literal_visit() {
        let items: Vec<_> = (0..1000).map(Value::Int).collect();
        let mut schema = Value::Dict(crate::dict! {"enum" => items});
        for n in 1..=20 {
            let other = Value::Dict(crate::dict! {"const" => Value::Int(-n)});
            schema = Value::Dict(crate::dict! {"oneOf" => vec![schema, other]});
        }
        let error = super::canonicalize(&schema, "tools").err().expect("rewrite work limit");
        assert!(error.message.contains("MAX_GRAMMAR_SCHEMA_WORK"), "{}", error.message);
    }

    #[test]
    fn one_of_shape_skips_duplicate_required_names() {
        let desc = "x".repeat(4000);
        let dup_req = vec![r#""k""#; 300].join(",");
        let schema = v(&format!(
            r##"{{"$defs":{{"a":{{"const":"a","description":"{desc}"}}}},
            "oneOf":[
                {{"type":"object","properties":{{"k":{{"$ref":"#/$defs/a"}}}},"required":[{dup_req}]}},
                {{"type":"object","properties":{{"k":{{"const":"b"}}}},"required":["k"]}}
            ]}}"##
        ));
        assert!(answer_request(&schema).is_ok(), "duplicate required names must not re-evaluate $ref shape");
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(400))]
        /// tool_schema.matches is the reference: a served rewrite takes the values of the client's schema.
        #[test]
        fn a_served_rewrite_takes_the_same_values(
            keyword in prop::sample::select(vec!["allOf", "oneOf"]),
            branches in prop::collection::vec(branch(), 1..4),
            fields in prop::collection::btree_map(prop::sample::select(vec!["a", "b", "c", "d"]),
                prop::sample::select(vec!["1", "2.5", "\"a\"", "null", "true"]), 0..4),
            scalar in prop::option::of(prop::sample::select(vec!["1", "1.0", "\"a\"", "null", "true", "[]"])),
        ) {
            let node = v(&format!(r#"{{"{keyword}": [{}]}}"#, branches.join(",")));
            let schema = crate::structured::testing::wrap(&node);
            let Ok(result) = answer_request(&schema) else { return Ok(()) };
            let rewritten = spec(&result);
            let fields: Dict = fields.into_iter().map(|(k, x)| (k.to_string(), v(x))).collect();
            let x = scalar.map_or(Value::Dict(fields), v);
            let value = Value::Dict(crate::dict! {"x" => x});
            let takes = |schema: &Value| matches(&value, schema, schema, &mut WorkBudget::new()).unwrap();
            prop_assert_eq!(takes(&rewritten), takes(&schema), "{:?} {:?}", rewritten, value);
        }
    }
}
