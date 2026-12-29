//! server/schema_exact.py: the keyword allow-list of structured output. A schema is served only when the engine
//! grammar takes exactly the documents that the schema allows, except for the named grammar-stricter policies of
//! STRICTER. xgrammar's converter reads one branch of each schema node; a value keyword that the node's branch drops is
//! a 400 constraint_keyword that names the keyword and the node's JSON pointer.
//!
//! check_schema validates prefixItems before this walk. [super::crash] covers malformed subtrees
//! from direct callers that skip that validation.
use super::crash;
use super::pattern_grammar::refusal;
use crate::error::ApiError;
use crucible_chat::pyjson::float_repr;
use crucible_chat::tools::schema::{is_schema_limit, matches, WorkBudget, MAX_SCHEMA_NODES};
use crucible_chat::tools::{py_items, ToolError};
use crucible_chat::value::{py_cmp_num, py_eq};
use crucible_chat::{Dict, Value};
use indexmap::IndexMap;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

/// The grammar takes fewer documents than the schema in these cases only (docs/OPENAI_CLIENTS.md).
pub const STRICTER: [&str; 7] = [
    "an object with properties and no additionalProperties holds no other property",
    "a pattern matches the whole string, not a part of it",
    "a format of BUILTIN_FORMATS is an assertion",
    "a string with minLength or maxLength holds no escape sequence",
    "a number with a bound holds only the decimals of the bound's grid",
    "a format grammar takes a part of the format's values only (server/format_grammar.py)",
    "a raw text parameter with minLength, maxLength, pattern or format holds no line end and no '<'",
];
/// Keywords that the grammar cannot enforce: a 400 that names the keyword, anywhere in the schema.
pub const REFUSED: [&str; 27] = [
    "allOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
    "patternProperties",
    "propertyNames",
    "unevaluatedProperties",
    "unevaluatedItems",
    "contains",
    "minContains",
    "maxContains",
    "uniqueItems",
    "multipleOf",
    "minProperties",
    "maxProperties",
    "additionalItems",
    "$anchor",
    "$dynamicRef",
    "$dynamicAnchor",
    "$recursiveRef",
    "$recursiveAnchor",
    "$vocabulary",
];
/// Keywords that change where a reference binds: the schema root only.
const ROOT_ONLY: [&str; 2] = ["$id", "id"];
const DEFINITIONS: [&str; 2] = ["$defs", "definitions"];
/// The value keywords (VALUE = $ref, const, enum, anyOf, type + NUMBER + STRING + ARRAY + OBJECT).
pub const VALUE: [&str; 20] = [
    "$ref",
    "const",
    "enum",
    "anyOf",
    "type",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "properties",
    "required",
    "additionalProperties",
];
/// The formats that the converter enforces (JSONFormatToRegexPattern).
pub const BUILTIN_FORMATS: [&str; 14] = [
    "date",
    "date-time",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "json-pointer",
    "relative-json-pointer",
    "time",
    "uri",
    "uri-reference",
    "uri-template",
    "uuid",
];
/// Pattern escapes that cannot name a quote, a backslash or a control character.
const PATTERN_ESCAPES: &str = "dDwWsS.-^$|?*+()[]{}/,:;=!<>#&%'@`~_";
const MAX_DEPTH: usize = 64;
/// The work to compare the literals of a strict schema with its other keywords. The larger limit of a loose tool
/// (MAX_SCHEMA_WORK) does not apply to a schema that becomes a grammar.
const MAX_EXACT_WORK: i64 = 65536;
/// The number grammar's decimals: a grid of 10^-6; bounds of 1e15 or more break its range.
const GRID_DIGITS: i64 = 6;
const MAX_NUMBER_BOUND: i64 = 1_000_000_000_000_000;
/// The keys that the converter's cache key skips (SchemaParser::ComputeCacheKey).
const CONVERTER_ANNOTATIONS: [&str; 9] =
    ["title", "default", "description", "examples", "deprecated", "readOnly", "writeOnly", "$comment", "$schema"];

type Path = Vec<String>;

/// A path part for a name that is not a str (Python's tuple keeps the object; no node has such a path).
const NOT_TEXT: &str = "\u{0}not text";

fn join(path: &[String], parts: &[&str]) -> Path {
    let mut out = path.to_vec();
    out.extend(parts.iter().map(|p| p.to_string()));
    out
}

/// schema_exact.pointer: the JSON pointer of a path.
pub fn pointer(path: &[String]) -> String {
    let mut out = String::from("#");
    for part in path {
        out.push('/');
        out.push_str(&part.replace('~', "~0").replace('/', "~1"));
    }
    out
}

/// schema_exact.refuse (param None: check_exact sets it).
pub(super) fn refuse(keyword: &str, path: &[String], why: &str) -> ApiError {
    let detail = if why.is_empty() { String::new() } else { format!(" ({why})") };
    ApiError::new(format!(
        "Structured output does not support the JSON schema keyword {keyword}{detail} at {}.",
        pointer(path)
    ))
    .with_code("constraint_keyword")
}

/// schema_exact.impossible: no document matches the schema.
fn impossible(message: &str, path: &[String]) -> ApiError {
    ApiError::new(format!("{message} at {}.", pointer(path))).with_code("constraint_impossible")
}

/// schema_exact.empty_branch: the schema has valid documents, but this node has none.
fn empty_branch(message: &str, path: &[String]) -> ApiError {
    ApiError::new(format!(
        "{message} at {}. The schema has other valid documents, but the grammar cannot end a value that enters this \
         node. Remove the node, or make it unreachable.",
        pointer(path)
    ))
    .with_code("constraint_empty_branch")
}

/// schema_exact.ref_path: the tokens of a local reference, as tool_schema.resolve reads them.
pub fn ref_path(reference: &str) -> Path {
    reference.get(2..).unwrap_or("").split('/').map(|part| part.replace("~1", "/").replace("~0", "~")).collect()
}

/// A set of type values (Python's set(declared)): the items of a "type" list or the one value.
#[derive(Clone, Debug)]
struct Types(Vec<Value>);

impl Types {
    /// set(items): TypeError for an unhashable item; equal values (1, 1.0, True) are one item.
    fn of(items: &[Value]) -> Result<Types, ApiError> {
        let mut out: Vec<Value> = vec![];
        for item in items {
            if matches!(item, Value::List(_) | Value::Dict(_)) {
                return Err(crash("TypeError", &format!("unhashable type: '{}'", item.type_name())));
            }
            if !out.iter().any(|seen| same_key(seen, item)) {
                out.push(item.clone());
            }
        }
        Ok(Types(out))
    }

    fn named(name: &str) -> Types {
        Types(vec![Value::str(name)])
    }

    fn has(&self, name: &str) -> bool {
        self.0.iter().any(|t| t.as_str() == Some(name))
    }

    /// sorted(self - removed): TypeError when the items do not compare.
    fn sorted_without(&self, removed: &[Option<String>]) -> Result<Vec<Value>, ApiError> {
        let mut items: Vec<Value> = self
            .0
            .iter()
            .filter(|t| !removed.iter().any(|r| r.as_deref().is_some_and(|name| t.as_str() == Some(name))))
            .filter(|t| !(t.is_null() && removed.iter().any(Option::is_none)))
            .cloned()
            .collect();
        if items.iter().all(|t| matches!(t, Value::Str(_))) {
            items.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
            return Ok(items);
        }
        let numbers =
            items.iter().all(|t| matches!(t, Value::Int(_) | Value::Big(_) | Value::Float(_) | Value::Bool(_)));
        if items.len() > 1 && !numbers {
            return Err(crash("TypeError", "'<' not supported between instances"));
        }
        items.sort_by(|a, b| py_cmp_num(a, b).unwrap_or(Ordering::Equal));
        Ok(items)
    }
}

/// Python's hash-and-equality test of two set items.
fn same_key(a: &Value, b: &Value) -> bool {
    py_eq(a, b)
}

/// The dead types of a node: (None for the whole node, or a type name; the reason), in insertion order.
type Dead = Vec<(Option<String>, String)>;

/// schema_exact.Walk: one walk of a schema document. tool: a strict tool's parameters.
struct Walk<'a> {
    root: &'a Value,
    tool: bool,
    nodes: IndexMap<Path, &'a Value>,
    refs: Vec<(&'a str, Path)>,
    dead: HashMap<Path, Dead>,
    budget: WorkBudget,
}

impl<'a> Walk<'a> {
    fn run(&mut self) -> Result<(), ApiError> {
        self.node(self.root, vec![], 0)?;
        for (reference, path) in std::mem::take(&mut self.refs) {
            let target = ref_path(reference);
            let Some(schema) = self.nodes.get(&target).copied() else {
                return Err(refuse("$ref", &path, "the pointer does not name a schema of this document"));
            };
            Self::target(schema, &target)?;
        }
        self.productive()
    }

    /// Walk.target: strict mode closes even the plain {"type": "array"} and {"type": "object"} at a reference's target.
    fn target(schema: &Value, path: &[String]) -> Result<(), ApiError> {
        let Value::Dict(d) = schema else { return Ok(()) };
        let declared = match d.get("type") {
            None => return Ok(()),
            Some(Value::List(items)) => Types::of(items)?,
            Some(Value::Str(name)) => Types::named(name),
            Some(_) => return Ok(()),
        };
        if declared.has("array") && !d.contains_key("items") {
            return Err(refuse("items", path, "absent in a $ref target: the grammar holds no item"));
        }
        if declared.has("object") && !d.contains_key("properties") && !d.contains_key("additionalProperties") {
            return Err(refuse(
                "additionalProperties",
                path,
                "absent in a $ref target with no properties: the grammar holds no property",
            ));
        }
        Ok(())
    }

    fn node(&mut self, schema: &'a Value, path: Path, depth: usize) -> Result<(), ApiError> {
        if depth > MAX_DEPTH {
            return Err(
                ApiError::new("The JSON schema is too deep for structured output.").with_code("constraint_depth")
            );
        }
        self.nodes.insert(path.clone(), schema);
        let Value::Dict(d) = schema else { return Ok(()) };
        self.common(d, &path)?;
        if self.tool && path.is_empty() {
            // The call grammar reads the root (structured.tool_root): a root $ref or anyOf holds all its value keywords.
            if let Some(head) = ["$ref", "anyOf"].into_iter().find(|head| d.contains_key(*head)) {
                Self::beside(d, &path, head)?;
            }
        } else {
            self.branch(d, &path)?;
        }
        self.children(d, &path, depth)
    }

    fn common(&mut self, d: &'a Dict, path: &[String]) -> Result<(), ApiError> {
        for keyword in REFUSED {
            if d.contains_key(keyword) {
                return Err(refuse(keyword, path, ""));
            }
        }
        for keyword in ROOT_ONLY {
            if d.contains_key(keyword) && !path.is_empty() {
                return Err(refuse(keyword, path, "below the root"));
            }
        }
        if self.tool && !path.is_empty() {
            for keyword in DEFINITIONS {
                if d.contains_key(keyword) {
                    return Err(refuse(keyword, path, "below the root of a strict tool: a reference could bind to it"));
                }
            }
        }
        if matches!(d.get("items"), Some(Value::List(_))) {
            return Err(refuse("items", path, "array form"));
        }
        if let Some(reference) = d.get("$ref") {
            self.reference(reference, path)?;
        }
        if d.get("enum").is_some_and(|e| !matches!(e, Value::List(items) if !items.is_empty())) {
            return Err(impossible("A JSON schema enum must be a nonempty list", path));
        }
        Ok(())
    }

    fn reference(&mut self, reference: &'a Value, path: &[String]) -> Result<(), ApiError> {
        let Some(text) = reference.as_str().filter(|r| r.starts_with("#/")) else {
            return Err(refuse("$ref", path, "remote"));
        };
        if text.contains('%') {
            return Err(refuse("$ref", path, "percent-encoded"));
        }
        if self.tool && !path.is_empty() && !text.starts_with("#/$defs/") && !text.starts_with("#/definitions/") {
            return Err(refuse("$ref", path, "outside $defs in a strict tool"));
        }
        self.refs.push((text, path.to_vec()));
        Ok(())
    }

    /// Walk.branch: the converter's branch of this node must hold every value keyword of the node.
    fn branch(&mut self, d: &'a Dict, path: &[String]) -> Result<(), ApiError> {
        if d.contains_key("$ref") {
            Self::beside(d, path, "$ref")
        } else if d.contains_key("const") || d.contains_key("enum") {
            self.finite(d, path)
        } else if d.contains_key("anyOf") {
            Self::beside(d, path, "anyOf")
        } else if let Some(declared) = d.get("type") {
            let types = match declared {
                Value::List(items) => items.as_slice(),
                other => std::slice::from_ref(other),
            };
            if types.is_empty() {
                return Err(refuse("type", path, "an empty list"));
            }
            let types = Types::of(types)?;
            self.typed(d, path, &types)
        } else if d.contains_key("properties") {
            self.typed(d, path, &Types::named("object"))
        } else {
            // The any branch: no keyword limits the value.
            match VALUE.iter().find(|k| d.contains_key(**k)) {
                Some(keyword) => Err(refuse(keyword, path, "without type")),
                None => Ok(()),
            }
        }
    }

    /// Walk.beside: $ref and anyOf: no other value keyword may stand beside the head keyword.
    fn beside(d: &Dict, path: &[String], head: &str) -> Result<(), ApiError> {
        match VALUE.iter().find(|k| d.contains_key(**k) && **k != head) {
            Some(keyword) => Err(refuse(keyword, path, &format!("beside {head}"))),
            None => Ok(()),
        }
    }

    /// Walk.finite: const or enum: each value must match every other keyword of the node.
    fn finite(&mut self, d: &'a Dict, path: &[String]) -> Result<(), ApiError> {
        let head = if d.contains_key("const") { "const" } else { "enum" };
        if let Some(keyword) = uncheckable(d, head, self.root) {
            return Err(refuse(
                keyword,
                path,
                &format!("beside {head}: the server cannot check the {head} values against it"),
            ));
        }
        let rest = Value::Dict(d.iter().filter(|(k, _)| *k != head).map(|(k, v)| (k.clone(), v.clone())).collect());
        let values: Vec<&Value> = if head == "const" {
            vec![&d["const"]]
        } else {
            d["enum"].as_list().map(|items| items.iter().collect()).unwrap_or_default()
        };
        if values.iter().any(|v| wide_integer(v)) {
            return Err(refuse(
                head,
                path,
                "an integer outside the 64-bit range: the converter writes it as a float64, so the grammar would take \
                 another literal",
            ));
        }
        // Share one WorkBudget across all enum items (and across finite nodes in this schema). Clone drops
        // pointer-keyed caches while keeping remaining work; each temporary `single` check runs on its own
        // cache-free clone so reused stack addresses cannot collide in `types_cache`.
        let mut budget = self.budget.clone();
        for value in values {
            if !matches_with_budget(value, &rest, self.root, &mut budget)? {
                let mut failed = "type";
                for key in VALUE {
                    if let Some(rule) = rest.get(key) {
                        let single = Value::Dict([(key.to_string(), rule.clone())].into_iter().collect());
                        let mut diag = budget.clone();
                        let matched = matches_with_budget(value, &single, self.root, &mut diag);
                        budget = diag.clone();
                        if !matched? {
                            failed = key;
                            break;
                        }
                    }
                }
                self.budget = budget.clone();
                if head == "const" {
                    self.dead.insert(
                        path.to_vec(),
                        vec![(None, format!("The JSON schema const fails its {failed}: no value matches it"))],
                    );
                    return Ok(());
                }
                return Err(refuse(failed, path, "beside enum: an enum value fails it"));
            }
        }
        self.budget = budget.clone();
        Ok(())
    }

    fn typed(&mut self, d: &'a Dict, path: &[String], types: &Types) -> Result<(), ApiError> {
        if types.has("string") {
            let builtin = d.get("format").and_then(Value::as_str).is_some_and(|f| BUILTIN_FORMATS.contains(&f));
            for length in ["minLength", "maxLength"] {
                if d.contains_key(length) && (d.contains_key("pattern") || builtin) {
                    let beside = if d.contains_key("pattern") { "beside pattern" } else { "beside format" };
                    return Err(refuse(length, path, beside));
                }
            }
            if d.contains_key("pattern") && builtin {
                return Err(refuse("pattern", path, "beside format"));
            }
            if let Some(pattern) = d.get("pattern") {
                check_pattern(pattern, path)?;
            }
        }
        // A keyword of a type that the node does not have is ignored (a length beside type integer).
        let mut dead: Dead = vec![];
        for (kind, low, high) in [("string", "minLength", "maxLength"), ("array", "minItems", "maxItems")] {
            let (Some(a @ (Value::Int(_) | Value::Big(_))), Some(b @ (Value::Int(_) | Value::Big(_)))) =
                (d.get(low), d.get(high))
            else {
                continue;
            };
            if types.has(kind) && py_cmp_num(a, b) == Some(Ordering::Greater) {
                dead.push((Some(kind.to_string()), format!("The JSON schema has {low} above {high}")));
            }
        }
        if types.has("number") && number_range(d, path)? {
            dead.push((Some("number".to_string()), "The JSON schema number range is empty".to_string()));
        }
        if !dead.is_empty() {
            self.dead.insert(path.to_vec(), dead);
        }
        if types.has("object") {
            let empty = Value::Dict(Dict::new());
            let properties = d.get("properties").unwrap_or(&empty);
            let no_list = Value::List(vec![]);
            for name in py_iter(d.get("required").unwrap_or(&no_list))? {
                if !py_contains(properties, &name)? {
                    return Err(refuse("required", path, "a name that is not in properties"));
                }
            }
        }
        // The converter's strict mode closes an array without items and an object without additionalProperties,
        // except the plain {"type": "array"} and {"type": "object"} (its cache key skips CONVERTER_ANNOTATIONS).
        let others = d.keys().any(|k| k != "type" && !CONVERTER_ANNOTATIONS.contains(&k.as_str()));
        if types.has("array") && !d.contains_key("items") && others {
            let keyword = if d.contains_key("prefixItems") { "prefixItems" } else { "items" };
            return Err(refuse(
                keyword,
                path,
                "items is absent beside other keywords: the grammar holds no other item",
            ));
        }
        if types.has("object") && !d.contains_key("additionalProperties") && !d.contains_key("properties") && others {
            return Err(refuse(
                "additionalProperties",
                path,
                "absent beside other keywords and no properties: the grammar holds no property",
            ));
        }
        Ok(())
    }

    fn children(&mut self, d: &'a Dict, path: &[String], depth: usize) -> Result<(), ApiError> {
        for key in ["properties", "$defs", "definitions"] {
            if let Some(Value::Dict(children)) = d.get(key) {
                for (name, child) in children {
                    self.node(child, join(path, &[key, name]), depth + 1)?;
                }
            }
        }
        for key in ["anyOf", "prefixItems"] {
            if let Some(Value::List(children)) = d.get(key) {
                for (index, child) in children.iter().enumerate() {
                    self.node(child, join(path, &[key, &index.to_string()]), depth + 1)?;
                }
            }
        }
        for key in ["items", "additionalProperties"] {
            if let Some(child @ (Value::Dict(_) | Value::Bool(_))) = d.get(key) {
                self.node(child, join(path, &[key]), depth + 1)?;
            }
        }
        Ok(())
    }

    /// Walk.node_types: the types of a node's typed branch; None for a node that is not one.
    fn node_types(&self, d: &Dict, path: &[String]) -> Result<Option<Types>, ApiError> {
        if ["$ref", "const", "enum", "anyOf"].iter().any(|k| d.contains_key(*k)) {
            return Ok(None);
        }
        if self.tool && path.is_empty() {
            return Ok(Some(Types::named("object")));
        }
        let declared = match d.get("type") {
            None if d.contains_key("properties") => return Ok(Some(Types::named("object"))),
            None | Some(Value::Null) => return Ok(None),
            Some(declared) => declared,
        };
        Ok(Some(match declared {
            Value::List(items) => Types::of(items)?,
            other => Types::of(std::slice::from_ref(other))?,
        }))
    }

    /// Walk.alternatives: the ways to a value of this node, each the list of nodes that it needs.
    fn alternatives(&self, d: &Dict, path: &[String]) -> Result<Vec<Vec<Path>>, ApiError> {
        if let Some(reference) = d.get("$ref").and_then(Value::as_str) {
            return Ok(vec![vec![ref_path(reference)]]);
        }
        if let Some(branches) = d.get("anyOf").filter(|_| !d.contains_key("const") && !d.contains_key("enum")) {
            return Ok((0..py_len(branches)?).map(|i| vec![join(path, &["anyOf", &i.to_string()])]).collect());
        }
        let no_dead = vec![];
        let dead = self.dead.get(path).unwrap_or(&no_dead);
        let types = self.node_types(d, path)?;
        if dead.iter().any(|(kind, _)| kind.is_none()) {
            return Ok(vec![]);
        }
        let Some(types) = types else { return Ok(vec![vec![]]) };
        let removed: Vec<Option<String>> = dead.iter().map(|(kind, _)| kind.clone()).collect();
        let mut ways = vec![];
        for kind in types.sorted_without(&removed)? {
            let mut need = vec![];
            if kind.as_str() == Some("object") {
                let empty = Value::Dict(Dict::new());
                let properties = d.get("properties").unwrap_or(&empty);
                let no_list = Value::List(vec![]);
                for name in py_iter(d.get("required").unwrap_or(&no_list))? {
                    if !py_contains(properties, &name)? {
                        continue;
                    }
                    let text = name.as_str().unwrap_or(NOT_TEXT);
                    let false_parameter = self.tool && path.is_empty() && {
                        let child = properties.get(text);
                        child.is_some_and(|c| self.false_ref(c))
                    };
                    if !false_parameter {
                        need.push(join(path, &["properties", text]));
                    }
                }
            } else if kind.as_str() == Some("array") {
                let prefix = match d.get("prefixItems") {
                    None => 0,
                    Some(v) => py_len(v)?,
                };
                let least = d.get("minItems").cloned().unwrap_or(Value::Int(0));
                let prefix_value = Value::Int(prefix as i64);
                let Some(order) = py_cmp_num(&least, &prefix_value) else {
                    return Err(crash("TypeError", "'<' not supported between instances"));
                };
                let count = if order == Ordering::Less {
                    match least {
                        Value::Int(i) => i.max(0) as usize,
                        Value::Bool(b) => usize::from(b),
                        _ => return Err(crash("TypeError", "'float' object cannot be interpreted as an integer")),
                    }
                } else {
                    prefix
                };
                need.extend((0..count).map(|i| join(path, &["prefixItems", &i.to_string()])));
                if order == Ordering::Greater {
                    need.push(join(path, &["items"]));
                }
            }
            ways.push(need);
        }
        Ok(ways)
    }

    /// Walk.edges: the nodes whose grammar a value of this node can enter.
    fn edges(&self, d: &Dict, path: &[String]) -> Result<Vec<Path>, ApiError> {
        if let Some(reference) = d.get("$ref").and_then(Value::as_str) {
            return Ok(vec![ref_path(reference)]);
        }
        if d.contains_key("const") || d.contains_key("enum") {
            return Ok(vec![]);
        }
        if let Some(branches) = d.get("anyOf") {
            return Ok((0..py_len(branches)?).map(|i| join(path, &["anyOf", &i.to_string()])).collect());
        }
        let types = self.node_types(d, path)?.unwrap_or(Types(vec![]));
        let mut out = vec![];
        if types.has("object") {
            if let Some(properties) = d.get("properties") {
                for name in py_iter(properties)? {
                    out.push(join(path, &["properties", name.as_str().unwrap_or(NOT_TEXT)]));
                }
            }
            if d.contains_key("additionalProperties") {
                out.push(join(path, &["additionalProperties"]));
            }
        }
        if types.has("array") {
            if let Some(prefix) = d.get("prefixItems") {
                out.extend((0..py_len(prefix)?).map(|i| join(path, &["prefixItems", &i.to_string()])));
            }
            if d.contains_key("items") {
                out.push(join(path, &["items"]));
            }
        }
        Ok(out)
    }

    /// Walk.productive: with no value at the root, no document matches (constraint_impossible); else a node that the
    /// grammar can enter and that has no value is an empty branch (constraint_empty_branch).
    fn productive(&self) -> Result<(), ApiError> {
        let mut table: HashMap<Path, bool> = HashMap::new();
        for (path, schema) in &self.nodes {
            if let Value::Bool(b) = schema {
                table.insert(path.clone(), *b);
            }
        }
        let mut rules: HashMap<&Path, Vec<Vec<Path>>> = HashMap::new();
        let mut users: HashMap<Path, Vec<&Path>> = HashMap::new();
        for (path, schema) in &self.nodes {
            if let Value::Dict(d) = schema {
                let ways = self.alternatives(d, path)?;
                let mut needs: Vec<&Path> = ways.iter().flatten().collect();
                needs.sort();
                needs.dedup();
                for need in needs {
                    users.entry(need.clone()).or_default().push(path);
                }
                rules.insert(path, ways);
            }
        }
        let mut work: Vec<&Path> = self.nodes.keys().filter(|p| rules.contains_key(p)).collect();
        while let Some(path) = work.pop() {
            if table.get(path).copied().unwrap_or(false) {
                continue;
            }
            let Some(ways) = rules.get(path) else { continue };
            if ways.iter().any(|way| way.iter().all(|need| table.get(need).copied().unwrap_or(false))) {
                table.insert(path.clone(), true);
                if let Some(next) = users.get(path) {
                    work.extend(next.iter().copied());
                }
            }
        }
        let mut reach: HashSet<Path> = HashSet::new();
        let mut stack: Vec<Path> = vec![vec![]];
        while let Some(path) = stack.pop() {
            if reach.contains(&path) {
                continue;
            }
            let Some(Value::Dict(d)) = self.nodes.get(&path).copied() else { continue };
            stack.extend(self.edges(d, &path)?);
            reach.insert(path);
        }
        let has_value = |p: &Path| table.get(p).copied().unwrap_or(false);
        let root_ok = has_value(&vec![]);
        for (path, schema) in self.nodes.iter().rev() {
            if !reach.contains(path) || self.false_ref(schema) {
                continue;
            }
            if !has_value(path) || (root_ok && self.dead.contains_key(path)) {
                let no_dead = vec![];
                let dead = self.dead.get(path).unwrap_or(&no_dead);
                let message = dead
                    .iter()
                    .find(|(kind, _)| kind.is_none())
                    .map(|(_, m)| m.clone())
                    .filter(|m| !m.is_empty())
                    .or_else(|| dead.first().map(|(_, m)| m.clone()))
                    .unwrap_or_else(|| "The JSON schema node has no finite value that matches it".to_string());
                return Err(if root_ok { empty_branch(&message, path) } else { impossible(&message, path) });
            }
        }
        Ok(())
    }

    /// Walk.false_ref: a reference (chain) to the schema false.
    fn false_ref(&self, schema: &Value) -> bool {
        let mut seen: HashSet<Path> = HashSet::new();
        let mut schema = Some(schema);
        while let Some(Value::Dict(d)) = schema {
            let only_ref =
                d.contains_key("$ref") && d.keys().all(|k| k == "$ref" || CONVERTER_ANNOTATIONS.contains(&k.as_str()));
            if !only_ref {
                break;
            }
            let Some(reference) = d["$ref"].as_str() else { break };
            let target = ref_path(reference);
            if !seen.insert(target.clone()) {
                return false;
            }
            schema = self.nodes.get(&target).copied();
        }
        matches!(schema, Some(Value::Bool(false)))
    }
}

/// Python iteration (a list's items, a dict's keys, a str's characters); TypeError for others.
fn py_iter(value: &Value) -> Result<Vec<Value>, ApiError> {
    py_items(value).map(|items| items.into_owned()).map_err(|e| crash("TypeError", &e.to_string()))
}

/// len(value).
fn py_len(value: &Value) -> Result<usize, ApiError> {
    match value {
        Value::List(items) => Ok(items.len()),
        Value::Dict(d) => Ok(d.len()),
        Value::Str(s) => Ok(s.chars().count()),
        other => Err(crash("TypeError", &format!("object of type '{}' has no len()", other.type_name()))),
    }
}

/// \`item in container\`.
fn py_contains(container: &Value, item: &Value) -> Result<bool, ApiError> {
    match (container, item) {
        (Value::Dict(_), Value::List(_) | Value::Dict(_)) => Err(crash("TypeError", "unhashable type")),
        (Value::Dict(d), Value::Str(name)) => Ok(d.contains_key(name)),
        (Value::Dict(_), _) => Ok(false),
        (Value::List(items), _) => Ok(items.iter().any(|x| py_eq(x, item))),
        (Value::Str(text), Value::Str(part)) => Ok(text.contains(part.as_str())),
        _ => Err(crash("TypeError", "argument of this type is not a container")),
    }
}

/// tool_schema.matches with a shared budget: a schema limit error is a 400 constraint_limit; any other fault is a
/// Python exception that reaches the handler.
fn matches_with_budget(
    value: &Value,
    schema: &Value,
    root: &Value,
    budget: &mut WorkBudget,
) -> Result<bool, ApiError> {
    matches(value, schema, root, budget).map_err(|e| {
        if is_schema_limit(&e) {
            let message = match e {
                ToolError::Value(m) => m,
                other => other.to_string(),
            };
            ApiError::new(message).with_code("constraint_limit")
        } else {
            crash("ValueError", &e.to_string())
        }
    })
}

/// A Python Decimal of a finite int or float bound: digits * 10^exponent.
#[derive(Clone, Debug)]
struct Decimal {
    negative: bool,
    /// Decimal digits without leading zeros (empty for zero).
    digits: Vec<u8>,
    exponent: i64,
}

impl Decimal {
    /// Decimal(str(value)) of an int or a float.
    fn of(value: &Value) -> Decimal {
        let text = match value {
            Value::Int(i) => i.to_string(),
            Value::Big(text) => text.clone(),
            Value::Float(f) => float_repr(*f),
            _ => "0".to_string(),
        };
        let negative = text.starts_with('-');
        let body = text.trim_start_matches('-');
        let (mantissa, exponent) = match body.split_once(['e', 'E']) {
            Some((m, e)) => (m, e.parse::<i64>().unwrap_or(0)),
            None => (body, 0),
        };
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let mut digits: Vec<u8> = whole.bytes().chain(fraction.bytes()).map(|b| b - b'0').collect();
        let leading = digits.iter().take_while(|d| **d == 0).count();
        digits.drain(..leading);
        Decimal { negative, digits, exponent: exponent - fraction.len() as i64 }
    }

    fn is_zero(&self) -> bool {
        self.digits.iter().all(|d| *d == 0)
    }

    /// The comparison of two decimals (exact).
    fn cmp(&self, other: &Decimal) -> Ordering {
        let sign = |d: &Decimal| {
            if d.is_zero() {
                0
            } else if d.negative {
                -1
            } else {
                1
            }
        };
        let (a, b) = (sign(self), sign(other));
        if a != b || a == 0 {
            return a.cmp(&b);
        }
        let magnitude = Self::cmp_magnitude(self, other);
        if a < 0 {
            magnitude.reverse()
        } else {
            magnitude
        }
    }

    fn cmp_magnitude(a: &Decimal, b: &Decimal) -> Ordering {
        let trim = |d: &Decimal| -> (Vec<u8>, i64) {
            let mut digits = d.digits.clone();
            let mut exponent = d.exponent;
            while digits.last() == Some(&0) {
                digits.pop();
                exponent += 1;
            }
            (digits, exponent)
        };
        let (da, ea) = trim(a);
        let (db, eb) = trim(b);
        // The position of the leading digit decides first.
        let lead_a = da.len() as i64 + ea;
        let lead_b = db.len() as i64 + eb;
        if lead_a != lead_b {
            return lead_a.cmp(&lead_b);
        }
        da.cmp(&db)
    }

    /// (self * 10^6) rounded with ceil (up) or floor, and whether it is an integer already.
    fn grid(&self, up: bool) -> (i128, bool) {
        let exponent = self.exponent + GRID_DIGITS;
        if exponent >= 0 {
            let mut value: i128 = 0;
            for d in &self.digits {
                value = value * 10 + i128::from(*d);
            }
            for _ in 0..exponent {
                value *= 10;
            }
            return (if self.negative { -value } else { value }, true);
        }
        let cut = self.digits.len() as i64 + exponent;
        let (whole, fraction) =
            if cut <= 0 { (&self.digits[..0], &self.digits[..]) } else { self.digits.split_at(cut as usize) };
        let mut value: i128 = 0;
        for d in whole {
            value = value * 10 + i128::from(*d);
        }
        let exact = fraction.iter().all(|d| *d == 0);
        let value = if self.negative { -value } else { value };
        if exact {
            return (value, true);
        }
        // A cut fraction: ceil moves a positive value up; floor moves a negative value down.
        let adjust = match (up, self.negative) {
            (true, false) => 1,
            (false, true) => -1,
            _ => 0,
        };
        (value + adjust, false)
    }
}

/// abs(value) >= 1e15 for an int or a float.
fn wide_bound(value: &Value) -> bool {
    match value {
        Value::Int(i) => i128::from(*i).abs() >= i128::from(MAX_NUMBER_BOUND),
        Value::Big(_) => true,
        Value::Float(f) => f.abs() >= MAX_NUMBER_BOUND as f64,
        _ => false,
    }
}

fn number(value: Option<&Value>) -> Option<&Value> {
    value.filter(|v| matches!(v, Value::Int(_) | Value::Big(_) | Value::Float(_)))
}

/// schema_exact.number_range: true when no number lies between the bounds. A range that holds numbers but no point of
/// the converter's grid is a 400 constraint_range.
fn number_range(d: &Dict, path: &[String]) -> Result<bool, ApiError> {
    for key in ["minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"] {
        if number(d.get(key)).is_some_and(wide_bound) {
            return Err(refuse(key, path, "a number bound of 1e15 or more: the number grammar cannot hold its range"));
        }
    }
    let mut low: Option<Decimal> = number(d.get("minimum")).map(Decimal::of);
    let mut low_open = false;
    if let Some(value) = number(d.get("exclusiveMinimum")).map(Decimal::of) {
        if low.as_ref().is_none_or(|l| value.cmp(l) != Ordering::Less) {
            low = Some(value);
            low_open = true;
        }
    }
    let mut high: Option<Decimal> = number(d.get("maximum")).map(Decimal::of);
    let mut high_open = false;
    if let Some(value) = number(d.get("exclusiveMaximum")).map(Decimal::of) {
        if high.as_ref().is_none_or(|h| value.cmp(h) != Ordering::Greater) {
            high = Some(value);
            high_open = true;
        }
    }
    let (Some(low), Some(high)) = (low, high) else { return Ok(false) };
    match low.cmp(&high) {
        Ordering::Greater => return Ok(true),
        Ordering::Equal if low_open || high_open => return Ok(true),
        _ => {}
    }
    let (mut first, first_exact) = low.grid(true);
    let (mut last, last_exact) = high.grid(false);
    if low_open && first_exact {
        first += 1;
    }
    if high_open && last_exact {
        last -= 1;
    }
    if first > last {
        return Err(ApiError::new(format!(
            "The number grammar writes decimals with at most 6 digits after the point, and none lies between the bounds \
             at {}. Widen the range to hold such a decimal.",
            pointer(path)
        ))
        .with_code("constraint_range"));
    }
    Ok(false)
}

/// schema_exact.wide_integer: true when value holds an integer outside the 64-bit range, at any depth.
fn wide_integer(value: &Value) -> bool {
    match value {
        Value::Big(_) => true,
        Value::List(items) => items.iter().any(wide_integer),
        Value::Dict(d) => d.values().any(wide_integer),
        _ => false,
    }
}

/// schema_exact.check_pattern.
fn check_pattern(pattern: &Value, path: &[String]) -> Result<(), ApiError> {
    let Value::Str(pattern) = pattern else { return Err(refuse("pattern", path, "not text")) };
    let chars: Vec<char> = pattern.chars().collect();
    let mut index = 0;
    while index < chars.len() {
        let c = chars[index];
        if c == '"' || (c as u32) < 32 {
            return Err(refuse("pattern", path, "a quote or a control character"));
        }
        if c == '\\' {
            let escaped = chars.get(index + 1);
            if !escaped.is_some_and(|e| PATTERN_ESCAPES.contains(*e)) {
                let text: String = escaped.map(|e| e.to_string()).unwrap_or_default();
                return Err(refuse("pattern", path, &format!("the escape \\{text}")));
            }
            index += 1;
        }
        index += 1;
    }
    // A part that the engine reads in another way than the pattern means (server/pattern_grammar.py).
    if let Some(reason) = refusal(pattern, Some(super::grammar_limits::MAX_PATTERN_BYTES)) {
        return Err(refuse("pattern", path, &reason));
    }
    Ok(())
}

/// One item of uncheckable's stack: the node \`rest\` (the head's node without the head keyword) or a value.
#[derive(Clone, Copy)]
enum Item<'a> {
    Rest,
    Value(&'a Value),
}

/// schema_exact.uncheckable: the first keyword (pattern or format) that tool_schema.matches does not check, in
/// \`rest\` (the node \`d\` without \`head\`) or in any schema that it holds or references.
fn uncheckable(d: &Dict, head: &str, root: &Value) -> Option<&'static str> {
    let mut seen: HashSet<usize> = HashSet::new();
    let mut stack: Vec<Option<Item>> = vec![Some(Item::Rest)];
    while let Some(item) = stack.pop() {
        let node: &Dict = match item {
            Some(Item::Rest) => d,
            Some(Item::Value(Value::Dict(node))) => {
                if !seen.insert(node as *const Dict as usize) {
                    continue;
                }
                node
            }
            _ => continue,
        };
        let has = |key: &str| node.contains_key(key) && !(matches!(item, Some(Item::Rest)) && key == head);
        let get = |key: &str| if has(key) { node.get(key) } else { None };
        for keyword in ["pattern", "format"] {
            if has(keyword) {
                return Some(keyword);
            }
        }
        for key in ["properties", "$defs", "definitions"] {
            if let Some(Value::Dict(children)) = get(key) {
                stack.extend(children.values().map(|v| Some(Item::Value(v))));
            }
        }
        for key in ["anyOf", "prefixItems", "allOf", "oneOf"] {
            if let Some(Value::List(children)) = get(key) {
                stack.extend(children.iter().map(|v| Some(Item::Value(v))));
            }
        }
        for key in ["items", "additionalProperties", "not"] {
            stack.push(get(key).map(Item::Value));
        }
        if let Some(reference) = get("$ref").and_then(Value::as_str).filter(|r| r.starts_with("#/")) {
            let mut target = Some(root);
            for part in ref_path(reference) {
                target = target.and_then(|t| t.as_dict()).and_then(|t| t.get(&part));
            }
            stack.push(target.map(Item::Value));
        }
    }
    None
}

/// schema_exact.check_exact: refuse a schema whose grammar would take a document that the schema forbids (or one that
/// is impossible). field: the request field of the 400 (response_format or tools).
pub fn check_exact(schema: &Value, field: &str, tool: bool) -> Result<(), ApiError> {
    let mut walk = Walk {
        root: schema,
        tool,
        nodes: IndexMap::new(),
        refs: vec![],
        dead: HashMap::new(),
        budget: WorkBudget::with_limits(MAX_SCHEMA_NODES, MAX_EXACT_WORK, "MAX_SCHEMA_NODES", "MAX_SCHEMA_WORK"),
    };
    walk.run().map_err(|mut error| {
        if error.status != 500 {
            error.param = Some(field.to_string());
        }
        error
    })
}

#[cfg(test)]
#[path = "schema_exact_tests.rs"]
mod tests;
