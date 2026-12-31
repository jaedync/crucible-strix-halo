//! server/template.py ChatTemplate: render the checkpoint's Jinja chat template (Flash-Next) with minijinja, set up
//! as the Python server sets up jinja2: trim_blocks, lstrip_blocks, the {% generation %} tag as a pass-through,
//! raise_exception, and a tojson that is json.dumps(value, ensure_ascii=False). Output and the trim and string
//! filters follow Python's str() and str.strip().
use crate::fs_bounded::{
    read_regular_utf8_bounded, CONFIG_JSON_LIMITS, MAX_CONFIG_BYTES, MAX_TEMPLATE_BYTES, MAX_TOKENIZER_CONFIG_BYTES,
};
use crate::glm5next;
use crate::inkling2;
use crate::muse_glimmer;
use crate::pyjson::{self, DumpOptions, LoadOptions};
use crate::pystr;
use crate::qwen4::{with_tool_choice_instruction, py_repr_with_limit, py_str_with_limit, template_effort, PyReprLimitError};
use crate::surrogates;
use crate::tools::hy4;
use crate::value::{py_cmp_num, Dict, Value};
use crate::{Error, Result};
use minijinja::value::{Kwargs, Rest, Value as JValue, ValueKind};
use minijinja::{Environment, ErrorKind, State};
use regex::Regex;
use std::collections::HashSet;
use std::io;
use std::path::Path;
use std::sync::LazyLock;

const RAISE_MARKER: &str = "\u{0}crucible-raise\u{0}";
const MAX_TOJSON_INDENT: i64 = 16;
const MAX_TOJSON_SEPARATOR_BYTES: usize = 16;
pub(crate) const MAX_TOJSON_OUTPUT_BYTES: usize = 32 << 20;
pub(crate) const MAX_JINJA_DEPTH: usize = 128;
/// Fuel charged per converted Jinja node to stop shared-Arc DAG expansion before heap exhaustion.
pub(crate) const FROM_JINJA_NODE_FUEL: u64 = 16;
/// Generous fuel budget for legitimate multi-hundred-kilotoken prompts while stopping tight adversarial loops.
const DEFAULT_TEMPLATE_FUEL: u64 = 10_000_000;

/// The template source and config of a checkpoint (template._read_template_sources).
pub fn read_template_sources(root: &Path) -> Result<(Value, String)> {
    let read_opt = |path: &Path, limit: u64| -> Result<Option<String>> {
        match read_regular_utf8_bounded(path, limit) {
            Ok(text) => Ok(Some(text)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(Error::io(path, e)),
        }
    };
    let parse_json = |path: &Path, text: &str| -> Result<Value> {
        pyjson::loads_with_limits(text, LoadOptions::default(), CONFIG_JSON_LIMITS)
            .map_err(|e| Error::Value(format!("{}: {e}", path.display())))
    };
    for folder in [root.to_path_buf(), root.join("tokenizer-compat")] {
        let cfg_path = folder.join("tokenizer_config.json");
        let jinja_path = folder.join("chat_template.jinja");
        let cfg_text = read_opt(&cfg_path, MAX_TOKENIZER_CONFIG_BYTES)?;
        let config = match cfg_text.as_deref() {
            Some(text) => Some(parse_json(&cfg_path, text)?),
            None => None,
        };
        let jinja_text = read_opt(&jinja_path, MAX_TEMPLATE_BYTES)?;
        if config.is_some() || jinja_text.is_some() {
            let config = config.unwrap_or_else(|| Value::Dict(Dict::new()));
            let template = jinja_text.or_else(|| config.get("chat_template").and_then(Value::as_str).map(str::to_string));
            if let Some(template) = template.filter(|t| !t.is_empty()) {
                return Ok((config, template));
            }
        }
    }
    let root_cfg = root.join("tokenizer_config.json");
    let text = read_regular_utf8_bounded(&root_cfg, MAX_TOKENIZER_CONFIG_BYTES).map_err(|e| Error::io(&root_cfg, e))?;
    let config = parse_json(&root_cfg, &text)?;
    match config.get("chat_template").and_then(Value::as_str) {
        Some(t) if !t.is_empty() => {
            let t = t.to_string();
            Ok((config, t))
        }
        _ => Err(Error::Value("The checkpoint must contain a string chat template.".into())),
    }
}

/// Detect the model from local metadata, not the checkpoint directory name.
pub fn model_family(root: &Path) -> &'static str {
    if crate::nemochonk::is_nemochonk(root) {
        return crate::nemochonk::FAMILY_NAME;
    }
    let k4mc = read_regular_utf8_bounded(&root.join("crucible_pack.json"), MAX_CONFIG_BYTES)
        .ok()
        .and_then(|t| pyjson::loads_with_limits(&t, LoadOptions::default(), CONFIG_JSON_LIMITS).ok())
        .is_some_and(|pack| pack.get("format").and_then(Value::as_str) == Some("hy4-exl3-mc"));
    let cfg_path = root.join(if k4mc { "config.k8.json" } else { "config.json" });
    let Some(config) = read_regular_utf8_bounded(&cfg_path, MAX_CONFIG_BYTES)
        .ok()
        .and_then(|t| pyjson::loads_with_limits(&t, LoadOptions::default(), CONFIG_JSON_LIMITS).ok())
    else {
        return "other";
    };
    let model_type = config.get("model_type").and_then(Value::as_str);
    if matches!(model_type, Some("deepseek_v41" | "deepseek_v41_text")) {
        return "deepseekv41";
    }
    if glm5next::is_model_type(model_type) {
        return "glm5next";
    }
    if model_type == Some(inkling2::MODEL_TYPE) {
        return "inkling2";
    }
    if muse_glimmer::is_model_type(model_type) {
        return "muse_glimmer";
    }
    if model_type == Some("hy_v4_flash") {
        return hy4::FAMILY;
    }
    if matches!(model_type, Some("qwen4" | "qwen4_text")) {
        return "qwen4";
    }
    if matches!(model_type, Some("qwen4_moe" | "qwen4_moe_text")) {
        let hidden = match config.get("text_config") {
            Some(Value::Dict(text)) if text.contains_key("hidden_size") => text.get("hidden_size"),
            _ => config.get("hidden_size"),
        };
        if hidden.is_some_and(|h| crate::value::py_eq(h, &Value::Int(2048))) {
            return "qwen4";
        }
    }
    "other"
}

static GENERATION_TAG: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\{%([-+]?)\s*(generation|endgeneration)\s*([-+]?)%\}").expect("pattern"));

/// {% generation %} ... {% endgeneration %} as a block that renders its body, with the same whitespace markers.
fn pass_generation(source: &str) -> String {
    GENERATION_TAG
        .replace_all(source, |caps: &regex::Captures| {
            let word = if &caps[2] == "generation" { "if true" } else { "endif" };
            format!("{{%{} {word} {}%}}", &caps[1], &caps[3])
        })
        .into_owned()
}

/// A JSON-like value as a template value: an int stays an int and a float a float. An int outside i128 becomes a
/// float (Python keeps every digit; such a number in a chat template value is not expected).
pub fn to_jinja(value: &Value) -> JValue {
    match value {
        Value::Null => JValue::from(()),
        Value::Bool(b) => JValue::from(*b),
        Value::Int(i) => JValue::from(*i),
        Value::Big(text) => match (text.parse::<i128>(), text.parse::<u128>()) {
            (Ok(i), _) => JValue::from(i),
            (_, Ok(u)) => JValue::from(u),
            _ => JValue::from(text.parse::<f64>().unwrap_or(f64::NAN)),
        },
        Value::Float(f) => JValue::from(*f),
        Value::Str(s) => JValue::from(s.as_str()),
        Value::List(items) => items.iter().map(to_jinja).collect(),
        Value::Dict(d) => JValue::from_pairs(d.iter().map(|(k, v)| (JValue::from(k.as_str()), to_jinja(v)))),
    }
}

/// A template value back to a JSON-like value (for tojson and Python's str()).
pub fn from_jinja(value: &JValue) -> std::result::Result<Value, minijinja::Error> {
    from_jinja_inner(None, value, 0)
}

pub(crate) fn from_jinja_fueled(state: &State, value: &JValue) -> std::result::Result<Value, minijinja::Error> {
    from_jinja_inner(Some(state), value, 0)
}

fn from_jinja_inner(state: Option<&State>, value: &JValue, depth: usize) -> std::result::Result<Value, minijinja::Error> {
    if depth > MAX_JINJA_DEPTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("template value exceeds maximum nesting depth of {MAX_JINJA_DEPTH}"),
        ));
    }
    if let Some(state) = state {
        state.consume_fuel(FROM_JINJA_NODE_FUEL)?;
    }
    Ok(match value.kind() {
        ValueKind::Undefined | ValueKind::None => Value::Null,
        ValueKind::Bool => Value::Bool(value.is_true()),
        ValueKind::Number if value.is_integer() => match value.as_i64() {
            Some(i) => Value::Int(i),
            None => Value::Big(value.to_string()),
        },
        ValueKind::Number => Value::Float(f64::try_from(value.clone())?),
        ValueKind::String => {
            let s = value.as_str().unwrap_or_default();
            if let Some(state) = state {
                let extra = (s.len() as u64) / 64;
                if extra > 0 {
                    state.consume_fuel(extra)?;
                }
            }
            Value::str(s)
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let mut items = Vec::new();
            for item in value.try_iter()?.checked() {
                items.push(from_jinja_inner(state, &item?, depth + 1)?);
            }
            Value::List(items)
        }
        ValueKind::Map => {
            let mut d = Dict::new();
            for key in value.try_iter()?.checked() {
                let key = key?;
                let item = value.get_item(&key)?;
                let key = match key.as_str() {
                    Some(k) => {
                        if let Some(state) = state {
                            let extra = (k.len() as u64) / 64;
                            if extra > 0 {
                                state.consume_fuel(extra)?;
                            }
                        }
                        k.to_string()
                    }
                    None => {
                        let key_val = from_jinja_inner(state, &key, depth + 1)?;
                        match state {
                            Some(st) => py_str_fueled(st, &key_val)?,
                            None => py_str_with_limit(&key_val, MAX_TOJSON_OUTPUT_BYTES, MAX_JINJA_DEPTH)
                                .map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))?,
                        }
                    }
                };
                d.insert(key, from_jinja_inner(state, &item, depth + 1)?);
            }
            Value::Dict(d)
        }
        _ => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("Object of type {} is not JSON serializable", value.kind()),
            ))
        }
    })
}

/// Compute the remaining output byte ceiling (`min(remaining_fuel * 64, MAX_TOJSON_OUTPUT_BYTES)`).
pub(crate) fn output_byte_budget(state: &State) -> (Option<u64>, usize, usize) {
    let remaining_fuel = state.fuel_levels().map(|(_, rem)| rem);
    let remaining_bytes =
        remaining_fuel.map_or(MAX_TOJSON_OUTPUT_BYTES, |rem| usize::try_from(rem.saturating_mul(64)).unwrap_or(usize::MAX));
    let max_bytes = remaining_bytes.min(MAX_TOJSON_OUTPUT_BYTES);
    (remaining_fuel, remaining_bytes, max_bytes)
}

/// Map a byte-limit overflow to `OutOfFuel` when fuel-limited, otherwise `InvalidOperation`.
pub(crate) fn byte_limit_error(state: &State, detail: &str) -> minijinja::Error {
    let (remaining_fuel, remaining_bytes, _) = output_byte_budget(state);
    if remaining_bytes <= MAX_TOJSON_OUTPUT_BYTES {
        if let Some(rem) = remaining_fuel {
            let _ = state.consume_fuel(rem.max(1));
        }
        minijinja::Error::new(ErrorKind::OutOfFuel, detail.to_string())
    } else {
        minijinja::Error::new(ErrorKind::InvalidOperation, detail.to_string())
    }
}

fn map_py_repr_error(state: &State, err: PyReprLimitError) -> minijinja::Error {
    if err.is_output_too_large() {
        byte_limit_error(state, &err.to_string())
    } else {
        minijinja::Error::new(ErrorKind::InvalidOperation, err.to_string())
    }
}

/// Streaming bounded `py_str` metered against template fuel and byte ceiling.
pub(crate) fn py_str_fueled(state: &State, val: &Value) -> std::result::Result<String, minijinja::Error> {
    let (_, _, max_bytes) = output_byte_budget(state);
    let text = py_str_with_limit(val, max_bytes, MAX_JINJA_DEPTH).map_err(|e| map_py_repr_error(state, e))?;
    state.consume_fuel((text.len() as u64 / 64).max(1))?;
    Ok(text)
}

/// Streaming bounded `py_repr` metered against template fuel and byte ceiling.
pub(crate) fn py_repr_fueled(state: &State, val: &Value) -> std::result::Result<String, minijinja::Error> {
    let (_, _, max_bytes) = output_byte_budget(state);
    let text = py_repr_with_limit(val, max_bytes, MAX_JINJA_DEPTH).map_err(|e| map_py_repr_error(state, e))?;
    state.consume_fuel((text.len() as u64 / 64).max(1))?;
    Ok(text)
}

/// Python str() of a template value bounded by `min(cap_bytes, remaining byte budget)`.
pub(crate) fn py_text_bounded(
    state: &State,
    value: &JValue,
    cap_bytes: usize,
) -> std::result::Result<String, minijinja::Error> {
    if value.is_undefined() {
        return Ok(String::new());
    }
    let (_, _, budget_bytes) = output_byte_budget(state);
    let max_bytes = budget_bytes.min(cap_bytes);
    if let Some(s) = value.as_str() {
        if s.len() > max_bytes {
            return Err(byte_limit_error(state, "string output exceeds byte limit"));
        }
        state.consume_fuel((s.len() as u64 / 64).max(1))?;
        return Ok(s.to_string());
    }
    let val = from_jinja_fueled(state, value)?;
    let (_, _, after_budget) = output_byte_budget(state);
    let limit = after_budget.min(cap_bytes);
    let text = py_str_with_limit(&val, limit, MAX_JINJA_DEPTH).map_err(|e| map_py_repr_error(state, e))?;
    state.consume_fuel((text.len() as u64 / 64).max(1))?;
    Ok(text)
}

/// Python str() of a template value, metered against template fuel, byte ceiling, and nesting depth.
pub(crate) fn py_text(state: &State, value: &JValue) -> std::result::Result<String, minijinja::Error> {
    py_text_bounded(state, value, MAX_TOJSON_OUTPUT_BYTES)
}

fn trim_filter(state: &State, value: JValue, chars: Option<JValue>) -> std::result::Result<String, minijinja::Error> {
    let text = py_text(state, &value)?;
    match chars {
        Some(v) if !v.is_none() && !v.is_undefined() => {
            let set = py_text(state, &v)?;
            crate::template_guards::bounded_strip(state, &text, Some(&set), crate::template_guards::StripSide::Both)
        }
        _ => Ok(pystr::strip(&text).to_string()),
    }
}

fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    env.set_fuel(Some(DEFAULT_TEMPLATE_FUEL));
    let syntax = minijinja::syntax::SyntaxConfig::builder()
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build()
        .expect("the default delimiters");
    env.set_syntax(syntax);
    crate::template_guards::install(&mut env);
    env.set_formatter(|out, state, value| {
        let text = py_text(state, value)?;
        out.write_str(&text).map_err(|e| minijinja::Error::new(ErrorKind::WriteFailure, e.to_string()))
    });
    env.add_function("raise_exception", |state: &State, message: JValue| -> std::result::Result<JValue, minijinja::Error> {
        Err(minijinja::Error::new(ErrorKind::InvalidOperation, format!("{RAISE_MARKER}{}", py_text(state, &message)?)))
    });
    env.add_filter(
        "tojson",
        |state: &State, value: JValue, args: Rest<JValue>, kwargs: Kwargs| -> std::result::Result<String, minijinja::Error> {
            if args.len() > 1 {
                return Err(minijinja::Error::new(
                    ErrorKind::TooManyArguments,
                    "tojson takes at most 1 positional argument",
                ));
            }
            let kw_ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
            let indent: Option<i64> = kwargs.get("indent")?;
            let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
            let separators: Option<JValue> = kwargs.get("separators")?;
            kwargs.assert_all_used()?;
            let ensure_ascii = if let Some(pos) = args.first() {
                if kw_ensure_ascii.is_some() {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson got multiple values for argument 'ensure_ascii'",
                    ));
                }
                pos.is_true()
            } else {
                kw_ensure_ascii.unwrap_or(false)
            };
            let mut options = DumpOptions::python(ensure_ascii);
            if let Some(n) = indent {
                if !(0..=MAX_TOJSON_INDENT).contains(&n) {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("tojson indent must be in 0..={MAX_TOJSON_INDENT}"),
                    ));
                }
                options.indent = Some(" ".repeat(n as usize));
                options.item_separator = ",".into();
            }
            if let Some(seps) = separators {
                let (item_sep, key_sep) = parse_json_separators(&seps)?;
                options.item_separator = item_sep;
                options.key_separator = key_sep;
            }
            options.sort_keys = sort_keys.unwrap_or(false);
            let converted = from_jinja_fueled(state, &value)?;
            dumps_tojson_fueled(state, &converted, &options)
        },
    );
    env.add_filter(
        "dictsort",
        |state: &State, value: JValue, args: Rest<JValue>, kwargs: Kwargs| -> std::result::Result<JValue, minijinja::Error> {
            if args.len() > 3 {
                return Err(minijinja::Error::new(
                    ErrorKind::TooManyArguments,
                    "dictsort takes at most 3 positional arguments",
                ));
            }
            let kw_case_sensitive: Option<bool> = kwargs.get("case_sensitive")?;
            let kw_by: Option<&str> = kwargs.get("by")?;
            let kw_reverse: Option<bool> = kwargs.get("reverse")?;
            kwargs.assert_all_used()?;

            let case_sensitive = match (args.first(), kw_case_sensitive) {
                (Some(_), Some(_)) => {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "dictsort got multiple values for argument 'case_sensitive'",
                    ));
                }
                (Some(v), None) => v.is_true(),
                (None, Some(b)) => b,
                (None, None) => false,
            };
            let by = match (args.get(1), kw_by) {
                (Some(_), Some(_)) => {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "dictsort got multiple values for argument 'by'",
                    ));
                }
                (Some(v), None) => v.as_str().ok_or_else(|| {
                    minijinja::Error::new(ErrorKind::InvalidOperation, "dictsort 'by' must be a string")
                })?,
                (None, Some(s)) => s,
                (None, None) => "key",
            };
            let reverse = match (args.get(2), kw_reverse) {
                (Some(_), Some(_)) => {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "dictsort got multiple values for argument 'reverse'",
                    ));
                }
                (Some(v), None) => v.is_true(),
                (None, Some(b)) => b,
                (None, None) => false,
            };
            dictsort_filter(state, &value, case_sensitive, by, reverse)
        },
    );
    env.add_filter(
        "float",
        |value: JValue, args: Rest<JValue>, kwargs: Kwargs| -> std::result::Result<JValue, minijinja::Error> {
            if args.len() > 1 {
                return Err(minijinja::Error::new(
                    ErrorKind::TooManyArguments,
                    "float takes at most 1 positional argument",
                ));
            }
            let kw_default: Option<JValue> = kwargs.get("default")?;
            kwargs.assert_all_used()?;
            let default_val = match (args.first(), kw_default) {
                (Some(_), Some(_)) => {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "float got multiple values for argument 'default'",
                    ));
                }
                (Some(v), None) => jvalue_to_f64(v)?,
                (None, Some(v)) => jvalue_to_f64(&v)?,
                (None, None) => 0.0,
            };
            let num = match value.kind() {
                ValueKind::Bool => {
                    if value.is_true() {
                        1.0
                    } else {
                        0.0
                    }
                }
                ValueKind::Number => f64::try_from(value).unwrap_or(default_val),
                ValueKind::String => value.as_str().and_then(parse_python_float).unwrap_or(default_val),
                _ => default_val,
            };
            Ok(JValue::from(num))
        },
    );
    env.add_filter("trim", trim_filter);
    env.add_filter("string", |state: &State, value: JValue| -> std::result::Result<String, minijinja::Error> {
        py_text(state, &value)
    });
    env.add_filter("unique", unique_filter);
    env.add_filter(
        "sort",
        |state: &State, value: JValue, kwargs: Kwargs| -> std::result::Result<JValue, minijinja::Error> {
            let reverse: bool = kwargs.get::<Option<bool>>("reverse")?.unwrap_or(false);
            let case_sensitive: bool = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(false);
            let attribute: Option<&str> = kwargs.get("attribute")?;
            kwargs.assert_all_used()?;
            let mut entries: Vec<(JValue, JValue, Value)> = Vec::new();
            for item in value.try_iter()?.checked() {
                state.consume_fuel(1)?;
                let item = item?;
                let key_j = match attribute {
                    Some(attr) => crate::template_collections::resolve_dotted_path(state, &item, attr)?,
                    None => item.clone(),
                };
                let key_v = fold_sort_key(state, from_jinja_fueled(state, &key_j)?, case_sensitive)?;
                entries.push((item, JValue::from(()), key_v));
            }
            let sorted = stable_merge_sort(state, entries, reverse)?;
            Ok(JValue::from(sorted.into_iter().map(|(item, _, _)| item).collect::<Vec<_>>()))
        },
    );
    env
}

pub(crate) fn dumps_tojson_fueled(
    state: &State,
    value: &Value,
    options: &DumpOptions,
) -> std::result::Result<String, minijinja::Error> {
    let (_, _, max_bytes) = output_byte_budget(state);
    let rendered = pyjson::dumps_with_limit(value, options, max_bytes, MAX_JINJA_DEPTH).map_err(|e| {
        if e.is_output_too_large() {
            byte_limit_error(state, &e.to_string())
        } else {
            minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string())
        }
    })?;
    state.consume_fuel((rendered.len() as u64 / 64).max(1))?;
    Ok(rendered)
}

fn jvalue_to_f64(v: &JValue) -> std::result::Result<f64, minijinja::Error> {
    match v.kind() {
        ValueKind::Bool => Ok(if v.is_true() { 1.0 } else { 0.0 }),
        ValueKind::Number => f64::try_from(v.clone()),
        _ => Err(minijinja::Error::new(ErrorKind::InvalidOperation, format!("cannot convert {} to f64", v.kind()))),
    }
}

/// Canonical hash key matching `crate::value::py_eq` (`1 == 1.0 == True`, `-0.0 == 0 == False`, order-independent dicts).
/// Returns `None` if any nested value is `NaN`, because `NaN != NaN` under Python equality.
#[derive(Hash, PartialEq, Eq)]
enum UniqueKey {
    Null,
    I64(i64),
    BigInt(String),
    FloatBits(u64),
    Str(String),
    List(Vec<UniqueKey>),
    Dict(Vec<(String, UniqueKey)>),
}

fn value_to_unique_key(
    value: &Value,
    case_sensitive: bool,
    depth: usize,
) -> std::result::Result<Option<UniqueKey>, minijinja::Error> {
    if depth > MAX_JINJA_DEPTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("unique filter exceeds maximum nesting depth of {MAX_JINJA_DEPTH}"),
        ));
    }
    Ok(match value {
        Value::Null => Some(UniqueKey::Null),
        Value::Bool(b) => Some(UniqueKey::I64(i64::from(*b))),
        Value::Int(i) => Some(UniqueKey::I64(*i)),
        Value::Big(s) => match s.parse::<i64>() {
            Ok(i) => Some(UniqueKey::I64(i)),
            Err(_) => Some(UniqueKey::BigInt(s.clone())),
        },
        Value::Float(f) => {
            if f.is_nan() {
                return Ok(None);
            }
            if f.is_finite() && f.fract() == 0.0 {
                if *f == 0.0 {
                    Some(UniqueKey::I64(0))
                } else if *f >= (i64::MIN as f64) && *f < 9_223_372_036_854_775_808.0 {
                    Some(UniqueKey::I64(*f as i64))
                } else {
                    Some(UniqueKey::BigInt(format!("{f:.0}")))
                }
            } else {
                Some(UniqueKey::FloatBits(f.to_bits()))
            }
        }
        Value::Str(s) => Some(UniqueKey::Str(if case_sensitive { s.clone() } else { s.to_lowercase() })),
        Value::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                // Match Jinja2 `unique`: case-folding applies only to top-level string items, not nested elements.
                let Some(k) = value_to_unique_key(item, true, depth + 1)? else {
                    return Ok(None);
                };
                out.push(k);
            }
            Some(UniqueKey::List(out))
        }
        Value::Dict(d) => {
            let mut entries = Vec::with_capacity(d.len());
            for (k, v) in d {
                let Some(vk) = value_to_unique_key(v, true, depth + 1)? else {
                    return Ok(None);
                };
                entries.push((k.clone(), vk));
            }
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            Some(UniqueKey::Dict(entries))
        }
    })
}

fn unique_filter(state: &State, value: JValue, kwargs: Kwargs) -> std::result::Result<JValue, minijinja::Error> {
    let case_sensitive: bool = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(false);
    kwargs.assert_all_used()?;
    let mut seen: HashSet<UniqueKey> = HashSet::new();
    let mut out: Vec<JValue> = Vec::new();
    for item in value.try_iter()?.checked() {
        state.consume_fuel(1)?;
        let item = item?;
        let v = from_jinja_fueled(state, &item)?;
        match value_to_unique_key(&v, case_sensitive, 0)? {
            Some(key) => {
                if seen.insert(key) {
                    out.push(item);
                }
            }
            None => out.push(item),
        }
    }
    Ok(JValue::from(out))
}

/// Parse a Python `float(s)` string, including Python 3.6+ digit underscores (`1_000.5`) and `inf`/`nan`.
fn parse_python_float(raw: &str) -> Option<f64> {
    let s = pystr::strip(raw);
    if s.is_empty() {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    let unsigned = lower.strip_prefix(['+', '-']).unwrap_or(&lower);
    if matches!(unsigned, "inf" | "infinity" | "nan") {
        return lower.parse::<f64>().ok();
    }
    if !s.contains('_') {
        return s.parse::<f64>().ok();
    }
    let cleaned = strip_python_float_underscores(s)?;
    cleaned.parse::<f64>().ok()
}

fn strip_python_float_underscores(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    for (i, &b) in bytes.iter().enumerate() {
        if !b.is_ascii() {
            return None;
        }
        if b == b'_' {
            let prev = i.checked_sub(1).and_then(|j| bytes.get(j).copied())?;
            let next = bytes.get(i + 1).copied()?;
            if !prev.is_ascii_digit() || !next.is_ascii_digit() {
                return None;
            }
        } else {
            out.push(b as char);
        }
    }
    Some(out)
}

fn parse_json_separators(seps: &JValue) -> std::result::Result<(String, String), minijinja::Error> {
    if !matches!(seps.kind(), ValueKind::Seq | ValueKind::Iterable) {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "tojson separators must be a 2-tuple of strings",
        ));
    }
    let mut items = Vec::with_capacity(3);
    for item in seps.try_iter()?.checked().take(3) {
        items.push(item?);
    }
    if items.len() != 2 {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "tojson separators must have exactly 2 elements",
        ));
    }
    if items[0].kind() != ValueKind::String || items[1].kind() != ValueKind::String {
        return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "tojson separators must be strings"));
    }
    let (Some(item_sep), Some(key_sep)) = (items[0].as_str(), items[1].as_str()) else {
        return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "tojson separators must be strings"));
    };
    if item_sep.len() > MAX_TOJSON_SEPARATOR_BYTES || key_sep.len() > MAX_TOJSON_SEPARATOR_BYTES {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("tojson separators must be at most {MAX_TOJSON_SEPARATOR_BYTES} bytes each"),
        ));
    }
    Ok((item_sep.to_string(), key_sep.to_string()))
}

fn dictsort_filter(
    state: &State,
    value: &JValue,
    case_sensitive: bool,
    by: &str,
    reverse: bool,
) -> std::result::Result<JValue, minijinja::Error> {
    if value.kind() != ValueKind::Map {
        return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "dictsort requires a mapping"));
    }
    let by_key = match by {
        "key" => true,
        "value" => false,
        other => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("dictsort 'by' must be 'key' or 'value', got {other:?}"),
            ));
        }
    };
    let mut entries: Vec<(JValue, JValue, Value)> = Vec::new();
    for k in value.try_iter()?.checked() {
        state.consume_fuel(1)?;
        let k = k?;
        let v = value.get_item(&k)?;
        let raw_val = from_jinja_fueled(state, if by_key { &k } else { &v })?;
        let sort_val = fold_sort_key(state, raw_val, case_sensitive)?;
        entries.push((k, v, sort_val));
    }
    let sorted = stable_merge_sort(state, entries, reverse)?;
    Ok(JValue::from(sorted.into_iter().map(|(k, v, _)| JValue::from(vec![k, v])).collect::<Vec<_>>()))
}

/// Pre-fold a top-level string sort key once (matching Jinja2 `sort`/`dictsort` case-insensitivity) with fuel/byte caps.
pub(crate) fn fold_sort_key(
    state: &State,
    key: Value,
    case_sensitive: bool,
) -> std::result::Result<Value, minijinja::Error> {
    if case_sensitive {
        return Ok(key);
    }
    match key {
        Value::Str(s) => {
            let (_, _, max_bytes) = output_byte_budget(state);
            if s.len() > max_bytes {
                return Err(byte_limit_error(state, "sort key exceeds byte limit"));
            }
            let folded = s.to_lowercase();
            if folded.len() > max_bytes {
                return Err(byte_limit_error(state, "sort key exceeds byte limit"));
            }
            state.consume_fuel((folded.len() as u64 / 64).max(1))?;
            Ok(Value::Str(folded))
        }
        other => Ok(other),
    }
}

pub(crate) fn py_cmp_value(
    state: &State,
    a: &Value,
    b: &Value,
    depth: usize,
) -> std::result::Result<std::cmp::Ordering, minijinja::Error> {
    use std::cmp::Ordering;
    if depth > MAX_JINJA_DEPTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("sort value exceeds maximum nesting depth of {MAX_JINJA_DEPTH}"),
        ));
    }
    state.consume_fuel(1)?;
    let is_num = |v: &Value| matches!(v, Value::Bool(_) | Value::Int(_) | Value::Big(_) | Value::Float(_));
    if is_num(a) && is_num(b) {
        return Ok(py_cmp_num(a, b).unwrap_or(Ordering::Equal));
    }
    match (a, b) {
        (Value::Str(x), Value::Str(y)) => {
            let extra = (x.len().min(y.len()) as u64) / 64;
            if extra > 0 {
                state.consume_fuel(extra)?;
            }
            Ok(surrogates::py_cmp(x, y))
        }
        (Value::List(xs), Value::List(ys)) => {
            for (x, y) in xs.iter().zip(ys.iter()) {
                let ord = py_cmp_value(state, x, y, depth + 1)?;
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
            }
            Ok(xs.len().cmp(&ys.len()))
        }
        _ => Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("'<' not supported between instances of '{}' and '{}'", a.type_name(), b.type_name()),
        )),
    }
}

pub(crate) fn stable_merge_sort(
    state: &State,
    mut entries: Vec<(JValue, JValue, Value)>,
    reverse: bool,
) -> std::result::Result<Vec<(JValue, JValue, Value)>, minijinja::Error> {
    use std::cmp::Ordering;
    let len = entries.len();
    if len <= 1 {
        return Ok(entries);
    }
    let right_half = entries.split_off(len / 2);
    let left = stable_merge_sort(state, entries, reverse)?;
    let right = stable_merge_sort(state, right_half, reverse)?;
    let mut out = Vec::with_capacity(len);
    let mut li = left.into_iter().peekable();
    let mut ri = right.into_iter().peekable();
    while let (Some(l), Some(r)) = (li.peek(), ri.peek()) {
        let ord = py_cmp_value(state, &l.2, &r.2, 0)?;
        let take_left = if reverse { ord != Ordering::Less } else { ord != Ordering::Greater };
        if take_left {
            out.push(li.next().expect("peeked"));
        } else {
            out.push(ri.next().expect("peeked"));
        }
    }
    out.extend(li);
    out.extend(ri);
    Ok(out)
}

/// The render options of ChatTemplate.render.
#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub enable_thinking: bool,
    /// The Crucible level (api.EFFORTS).
    pub reasoning_effort: String,
    pub tools: Vec<Value>,
    pub tool_choice: Value,
    pub add_generation_prompt: bool,
    pub preserve_thinking: Option<bool>,
    /// The client's effort word (api.Request.effort_word).
    pub effort_word: Option<String>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions {
            enable_thinking: false,
            reasoning_effort: "xhigh".into(),
            tools: Vec::new(),
            tool_choice: Value::str("auto"),
            add_generation_prompt: true,
            preserve_thinking: None,
            effort_word: None,
        }
    }
}

// Both Hy4 versions have the same model_type. Only the Hy4.1 template restricts effort to these two words.
static HY4_TWO_EFFORTS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"\breasoning_effort\s+not\s+in\s*\[\s*(?:['"]no_think['"]\s*,\s*['"]high['"]|['"]high['"]\s*,\s*['"]no_think['"])\s*\]"#,
    )
    .expect("Hy4.1 effort list")
});

/// template.ChatTemplate (Flash-Next, Qwen4, Hy4-flash, Hy4.1-flash, Inkling 2, and GLM-5.3-Flash).
pub struct ChatTemplate {
    env: Environment<'static>,
    pub qwen4: bool,
    pub hy4: bool,
    hy4_max_effort: &'static str,
    pub inkling2: bool,
    pub glm5next: bool,
    pub muse_glimmer: bool,
    /// The *_token strings of the tokenizer config, passed to the template.
    pub special_tokens: Dict,
}

impl ChatTemplate {
    pub fn load(checkpoint: &Path) -> Result<ChatTemplate> {
        let (config, source) = read_template_sources(checkpoint)?;
        let family = model_family(checkpoint);
        let mut special_tokens = Dict::new();
        if let Some(d) = config.as_dict() {
            for (k, v) in d {
                if k.ends_with("_token") && matches!(v, Value::Str(_)) {
                    special_tokens.insert(k.clone(), v.clone());
                }
            }
        }
        Self::from_source_for_family(&source, family, special_tokens)
    }

    pub fn from_source(source: &str, qwen4: bool, special_tokens: Dict) -> Result<ChatTemplate> {
        Self::from_source_for_family(source, if qwen4 { "qwen4" } else { "other" }, special_tokens)
    }

    pub fn from_source_for_family(source: &str, family: &str, special_tokens: Dict) -> Result<ChatTemplate> {
        let mut env = environment();
        env.add_template_owned("chat", pass_generation(source)).map_err(|e| Error::Template(e.to_string()))?;
        let hy4 = family == hy4::FAMILY;
        Ok(ChatTemplate {
            env,
            qwen4: family == "qwen4",
            hy4,
            hy4_max_effort: if hy4 && HY4_TWO_EFFORTS.is_match(source) { "high" } else { "max" },
            inkling2: family == "inkling2",
            glm5next: family == "glm5next",
            muse_glimmer: family == "muse_glimmer",
            special_tokens,
        })
    }

    /// ChatTemplate.render: messages are the normalized chat messages (api.chat_messages).
    pub fn render(&self, messages: &[Value], options: &RenderOptions) -> Result<String> {
        self.render_with_vision(messages, options, false)
    }

    /// Render a chat prompt, optionally preserving multimodal image/video placeholders for `glm5_next`.
    pub fn render_with_vision(
        &self,
        messages: &[Value],
        options: &RenderOptions,
        vision_enabled: bool,
    ) -> Result<String> {
        self.render_owned(messages.to_vec(), options, vision_enabled)
    }

    /// render_with_vision for messages that the caller does not need after it.
    pub fn render_owned(
        &self,
        messages: Vec<Value>,
        options: &RenderOptions,
        vision_enabled: bool,
    ) -> Result<String> {
        let prepared = with_tool_choice_instruction(messages, &options.tool_choice, |message| message)?;
        let tools = if options.tool_choice.as_str() == Some("none") { Vec::new() } else { options.tools.clone() };
        let available = Value::List(tools);
        let prepared = if self.inkling2 {
            inkling2::canonicalize_messages(&prepared)?
        } else if self.glm5next {
            glm5next::canonicalize_messages(&prepared, vision_enabled)?
        } else if self.muse_glimmer {
            muse_glimmer::canonicalize_messages(&prepared)?
        } else {
            prepared
        };
        let reasoning_effort: Value = if self.inkling2 {
            inkling2::map_reasoning_effort(
                options.enable_thinking,
                options.effort_word.as_deref(),
                &options.reasoning_effort,
            )?
        } else if self.glm5next {
            glm5next::map_reasoning_effort(
                options.enable_thinking,
                options.effort_word.as_deref(),
                &options.reasoning_effort,
            )?
        } else if self.muse_glimmer {
            muse_glimmer::map_reasoning_effort(
                options.enable_thinking,
                options.effort_word.as_deref(),
                &options.reasoning_effort,
            )?
        } else if self.hy4 {
            let word = if !options.enable_thinking {
                "no_think"
            } else if matches!(options.effort_word.as_deref(), Some("xhigh" | "max")) {
                self.hy4_max_effort
            } else {
                "high"
            };
            Value::str(word)
        } else if self.qwen4 {
            let word = options.effort_word.clone().map_or(Value::Null, Value::Str);
            Value::str(template_effort(
                &Value::Bool(options.enable_thinking),
                &word,
                &Value::str(&options.reasoning_effort),
            ))
        } else {
            Value::Str(options.reasoning_effort.clone())
        };
        let mut context = Dict::new();
        context.insert("messages".into(), Value::List(prepared));
        context.insert("tools".into(), available);
        context.insert("add_generation_prompt".into(), Value::Bool(options.add_generation_prompt));
        context.insert("enable_thinking".into(), Value::Bool(options.enable_thinking));
        context.insert("reasoning_effort".into(), reasoning_effort);
        if let Some(preserve) = options.preserve_thinking {
            if self.glm5next {
                context.insert("clear_thinking".into(), Value::Bool(!preserve));
            } else {
                let key = if self.hy4 { "preserved_thinking" } else { "preserve_thinking" };
                context.insert(key.into(), Value::Bool(preserve));
            }
        }
        for (k, v) in &self.special_tokens {
            context.insert(k.clone(), v.clone());
        }
        if self.muse_glimmer && !context.contains_key("bos_token") {
            context.insert("bos_token".into(), Value::str(muse_glimmer::BOS_TOKEN));
        }
        let _ns_guard = crate::template_guards::NamespaceCleanupGuard::enter();
        let template = self.env.get_template("chat").map_err(|e| Error::Template(e.to_string()))?;
        template.render(to_jinja(&Value::Dict(context))).map_err(map_error)
    }
}

/// raise_exception in the template is an ApiError (HTTP 400); any other failure is a template error.
fn map_error(error: minijinja::Error) -> Error {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&error);
    while let Some(e) = source {
        if let Some(j) = e.downcast_ref::<minijinja::Error>() {
            if let Some(message) = j.detail().and_then(|d| d.strip_prefix(RAISE_MARKER)) {
                return Error::Value(message.to_string());
            }
        }
        source = e.source();
    }
    Error::Template(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(source: &str, context: Value) -> String {
        let t = ChatTemplate::from_source(source, false, Dict::new()).unwrap();
        let ctx = to_jinja(&context);
        let _ns_guard = crate::template_guards::NamespaceCleanupGuard::enter();
        t.env.get_template("chat").unwrap().render(ctx).unwrap()
    }

    #[test]
    fn python_str_and_tojson() {
        let ctx = pyjson::loads(r#"{"a": null, "b": true, "c": 1.0, "d": {"x": [1, "y"]}, "e": "\u00e9"}"#).unwrap();
        assert_eq!(render("{{ a }}|{{ b }}|{{ c }}|{{ d }}", ctx.clone()), "None|True|1.0|{'x': [1, 'y']}");
        assert_eq!(render("{{ d | tojson }}|{{ e | tojson }}", ctx), r#"{"x": [1, "y"]}|"é""#);
    }

    #[test]
    fn generation_tag_passes_through() {
        let ctx = pyjson::loads("{}").unwrap();
        assert_eq!(render("a{%- generation -%} b {%- endgeneration %}c", ctx), "abc");
    }

    #[test]
    fn raise_exception_is_a_value_error() {
        let t = ChatTemplate::from_source("{{ raise_exception('no') }}", false, Dict::new()).unwrap();
        assert_eq!(t.render(&[], &RenderOptions::default()), Err(Error::Value("no".into())));
    }

    /// Review R1 H4: K4-MC Hy4 packs have crucible_pack.json (format hy4-exl3-mc) and no config.json.
    #[test]
    fn model_family_detects_k4mc_hy4_pack() {
        let dir = std::env::temp_dir().join(format!("crucible-chat-k4mc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("crucible_pack.json"), r#"{"format": "hy4-exl3-mc"}"#).unwrap();
        std::fs::write(dir.join("config.k8.json"), r#"{"model_type": "hy_v4_flash"}"#).unwrap();
        let fam = model_family(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(fam, "hy4");
    }

    #[cfg(unix)]
    #[test]
    fn template_and_config_readers_reject_fifo_without_blocking() {
        use std::os::unix::fs::OpenOptionsExt;
        use std::process::Command;
        use std::sync::mpsc;
        use std::time::Duration;

        #[cfg(target_os = "macos")]
        const NONBLOCK: i32 = 0x0004;
        #[cfg(not(target_os = "macos"))]
        const NONBLOCK: i32 = 0x0800;

        let base = std::env::temp_dir().join(format!("crucible-chat-fifo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let assert_no_block = |label: &str, fifo: std::path::PathBuf, run: Box<dyn FnOnce() -> bool + Send>| {
            let status = Command::new("mkfifo").arg(&fifo).status().expect("mkfifo");
            assert!(status.success(), "mkfifo failed for {label}");
            let (tx, rx) = mpsc::channel();
            let handle = std::thread::spawn(move || {
                let _ = tx.send(run());
            });
            let rejected = match rx.recv_timeout(Duration::from_millis(500)) {
                Ok(v) => {
                    let _ = handle.join();
                    v
                }
                Err(_) => {
                    drop(std::fs::OpenOptions::new().write(true).custom_flags(NONBLOCK).open(&fifo));
                    let _ = handle.join();
                    panic!("{label} blocked on FIFO");
                }
            };
            assert!(rejected, "{label} must reject FIFO");
        };

        let d1 = base.join("tok-cfg");
        std::fs::create_dir_all(&d1).unwrap();
        let d1c = d1.clone();
        assert_no_block(
            "read_template_sources(tokenizer_config.json)",
            d1.join("tokenizer_config.json"),
            Box::new(move || read_template_sources(&d1c).is_err()),
        );

        let d2 = base.join("jinja");
        std::fs::create_dir_all(&d2).unwrap();
        let d2c = d2.clone();
        assert_no_block(
            "read_template_sources(chat_template.jinja)",
            d2.join("chat_template.jinja"),
            Box::new(move || read_template_sources(&d2c).is_err()),
        );

        let d3 = base.join("pack");
        std::fs::create_dir_all(&d3).unwrap();
        let d3c = d3.clone();
        assert_no_block(
            "model_family(crucible_pack.json)",
            d3.join("crucible_pack.json"),
            Box::new(move || model_family(&d3c) == "other"),
        );

        let d4 = base.join("cfg");
        std::fs::create_dir_all(&d4).unwrap();
        let d4c = d4.clone();
        assert_no_block(
            "model_family(config.json)",
            d4.join("config.json"),
            Box::new(move || model_family(&d4c) == "other"),
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn template_and_config_readers_reject_oversized_files_and_follow_symlinks() {
        let base = std::env::temp_dir().join(format!("crucible-chat-oversize-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        // 1. Oversized tokenizer_config.json (> 16 MiB) fails closed.
        let d1 = base.join("big-tok-cfg");
        std::fs::create_dir_all(&d1).unwrap();
        let mut big_tok = Vec::with_capacity((16 << 20) + 1);
        big_tok.extend_from_slice(br#"{"chat_template":"ok"}"#);
        big_tok.resize((16 << 20) + 1, b' ');
        std::fs::write(d1.join("tokenizer_config.json"), &big_tok).unwrap();
        assert!(read_template_sources(&d1).is_err(), "tokenizer_config.json > 16 MiB must fail");

        // 2. Oversized chat_template.jinja (> 4 MiB) fails closed.
        let d2 = base.join("big-jinja");
        std::fs::create_dir_all(&d2).unwrap();
        let mut big_tpl = Vec::with_capacity((4 << 20) + 1);
        big_tpl.extend_from_slice(b"ok");
        big_tpl.resize((4 << 20) + 1, b' ');
        std::fs::write(d2.join("chat_template.jinja"), &big_tpl).unwrap();
        assert!(read_template_sources(&d2).is_err(), "chat_template.jinja > 4 MiB must fail");

        // 3. Oversized crucible_pack.json (> 4 MiB) is ignored (does not trigger k4mc).
        let d3 = base.join("big-pack");
        std::fs::create_dir_all(&d3).unwrap();
        let mut big_pack = Vec::with_capacity((4 << 20) + 1);
        big_pack.extend_from_slice(br#"{"format":"hy4-exl3-mc"}"#);
        big_pack.resize((4 << 20) + 1, b' ');
        std::fs::write(d3.join("crucible_pack.json"), &big_pack).unwrap();
        std::fs::write(d3.join("config.k8.json"), r#"{"model_type":"hy_v4_flash"}"#).unwrap();
        assert_eq!(model_family(&d3), "other", "crucible_pack.json > 4 MiB must fail closed");

        // 4. Oversized config.json (> 4 MiB) returns "other".
        let d4 = base.join("big-cfg");
        std::fs::create_dir_all(&d4).unwrap();
        let mut big_cfg = Vec::with_capacity((4 << 20) + 1);
        big_cfg.extend_from_slice(br#"{"model_type":"hy_v4_flash"}"#);
        big_cfg.resize((4 << 20) + 1, b' ');
        std::fs::write(d4.join("config.json"), &big_cfg).unwrap();
        assert_eq!(model_family(&d4), "other", "config.json > 4 MiB must fail closed");

        // 5. Symlinks to regular files (HF snapshot layout) remain readable.
        #[cfg(unix)]
        {
            let blobs = base.join("blobs");
            let snap = base.join("snap");
            std::fs::create_dir_all(&blobs).unwrap();
            std::fs::create_dir_all(&snap).unwrap();
            std::fs::write(blobs.join("cfg"), r#"{"model_type":"qwen4"}"#).unwrap();
            std::fs::write(blobs.join("tok"), r#"{"chat_template":"hello"}"#).unwrap();
            std::os::unix::fs::symlink(blobs.join("cfg"), snap.join("config.json")).unwrap();
            std::os::unix::fs::symlink(blobs.join("tok"), snap.join("tokenizer_config.json")).unwrap();
            assert_eq!(model_family(&snap), "qwen4");
            let (_, tpl) = read_template_sources(&snap).expect("HF snapshot symlink must load");
            assert_eq!(tpl, "hello");
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn r4_l3_bytes_not_equal_to_string_and_checked_separators() {
        let mut env = environment();
        env.add_template("t", "{{ b is eq s }}|{{ b is ne s }}|{{ b is lt s }}|{{ b is sameas s }}").unwrap();
        let ctx = JValue::from_pairs([
            (JValue::from("b"), JValue::from_bytes(b"a".to_vec())),
            (JValue::from("s"), JValue::from("a")),
        ]);
        let rendered = env.get_template("t").unwrap().render(ctx).unwrap();
        assert_eq!(rendered, "False|True|False|False");

        let bad_iter = JValue::make_iterable(|| {
            std::iter::once(JValue::from(minijinja::Error::new(ErrorKind::InvalidOperation, "boom_sep_iter")))
        });
        let err = parse_json_separators(&bad_iter).expect_err("lazy iterator error must propagate");
        assert!(err.to_string().contains("boom_sep_iter"), "expected propagated error, got: {err}");
    }

    #[test]
    fn r4_m1_unsized_iterables_differing_by_one_and_error_propagation() {
        let mut env = environment();
        env.add_template("eq", "{{ a is eq b }}|{{ b is eq a }}|{{ a is eq a }}").unwrap();
        let a = JValue::make_iterable(|| [1i64].into_iter().filter(|_| true));
        let b = JValue::make_iterable(|| [1i64, 2].into_iter().filter(|_| true));
        assert_eq!(a.len(), None);
        assert_eq!(b.len(), None);
        let ctx = JValue::from_pairs([(JValue::from("a"), a.clone()), (JValue::from("b"), b)]);
        assert_eq!(env.get_template("eq").unwrap().render(ctx).unwrap(), "False|False|True");

        let bad = JValue::make_iterable(|| {
            [
                JValue::from(1i64),
                JValue::from(minijinja::Error::new(ErrorKind::InvalidOperation, "boom_unsized_eq")),
            ]
            .into_iter()
            .filter(|_| true)
        });
        env.add_template("err", "{{ a is eq bad }}").unwrap();
        let err_ctx = JValue::from_pairs([(JValue::from("a"), a), (JValue::from("bad"), bad)]);
        let err = env.get_template("err").unwrap().render(err_ctx).expect_err("trailing iterator error must propagate");
        assert!(err.to_string().contains("boom_unsized_eq"), "unexpected error: {err}");
    }
}
