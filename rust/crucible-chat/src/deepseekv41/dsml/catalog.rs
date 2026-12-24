//! The offered tools and the name that an invoke resolves to (exact, case-insensitive, or `::` suffix).
use crate::tools::frame::Definitions;
use crate::tools::schema::{resolve, WorkBudget};
use crate::value::Value;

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
pub(super) fn resolve_definition_name<'a>(definitions: &'a Definitions, name: &'a str) -> Option<&'a str> {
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
