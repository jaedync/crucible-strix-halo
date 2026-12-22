//! A call as a JSON object. Models write its fields in the spelling of other APIs, so the lenient readers of the tag
//! families and of the native JSON families (NemoChonk, Inkling) share this check.
use crate::pystr;
use crate::value::{Dict, Value};

/// Which spellings of a native JSON call the parser reads. The default is the form of the model's template.
#[derive(Clone, Debug, Default)]
pub enum CallForms {
    #[default]
    Template,
    /// Also other spellings, but not for the strict tools named here.
    Any { strict: Vec<String> },
}

impl CallForms {
    pub(crate) fn any_for(&self, name: &str) -> bool {
        matches!(self, CallForms::Any { strict } if !strict.iter().any(|s| s == name))
    }
}

/// Whether a field is given. Null holds nothing.
fn given(fields: &Dict, key: &str) -> bool {
    fields.get(key).is_some_and(|value| !value.is_null())
}

/// {"name", <one argument field>}, alone or in {"type": "function", "function": {...}}: the name and the value of the
/// argument field. None: not a call, or a call with two argument fields or an unknown field. An unknown field can be an
/// argument in the wrong place, so the reader does not drop it.
pub(crate) fn call_object<'a>(item: &'a Value, argument_keys: &[&str]) -> Option<(&'a str, &'a Value)> {
    let checked = |call: &Dict, known: &dyn Fn(&str) -> bool| {
        let kind = call.get("type").is_none_or(|t| t.is_null() || t.as_str() == Some("function"));
        kind && call.keys().all(|key| matches!(key.as_str(), "type" | "id") || known(key))
    };
    let outer = item.as_dict()?;
    let fields = match outer.get("function") {
        Some(Value::Dict(function)) if checked(outer, &|key| key == "function") => function,
        Some(_) => return None,
        None => outer,
    };
    if !checked(fields, &|key| key == "name" || argument_keys.contains(&key)) {
        return None;
    }
    let name = pystr::strip(fields.get("name")?.as_str()?);
    let mut arguments = argument_keys.iter().filter(|key| given(fields, key)).map(|key| &fields[*key]);
    let first = arguments.next().unwrap_or(&Value::Null);
    arguments.next().is_none().then_some((name, first))
}
