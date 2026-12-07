//! server/template.py ChatTemplate: render the checkpoint's Jinja chat template (Flash-Next) with minijinja, set up
//! as the Python server sets up jinja2: trim_blocks, lstrip_blocks, the {% generation %} tag as a pass-through,
//! raise_exception, and a tojson that is json.dumps(value, ensure_ascii=False). Output and the trim and string
//! filters follow Python's str() and str.strip().
use crate::inkling2;
use crate::pyjson::{self, DumpOptions};
use crate::pystr;
use crate::qwen4::{prepare_chat_inputs, py_str, template_effort};
use crate::surrogates;
use crate::value::{Dict, Value};
use crate::{Error, Result};
use minijinja::value::{Kwargs, Value as JValue, ValueKind};
use minijinja::{Environment, ErrorKind};
use regex::Regex;
use std::path::Path;
use std::sync::LazyLock;

const RAISE_MARKER: &str = "\u{0}crucible-raise\u{0}";

/// The template source and config of a checkpoint (template._read_template_sources).
pub fn read_template_sources(root: &Path) -> Result<(Value, String)> {
    let read_json = |path: &Path| -> Result<Value> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        pyjson::loads(&text).map_err(|e| Error::Value(format!("{}: {e}", path.display())))
    };
    for folder in [root.to_path_buf(), root.join("tokenizer-compat")] {
        let cfg_path = folder.join("tokenizer_config.json");
        let jinja_path = folder.join("chat_template.jinja");
        if cfg_path.exists() || jinja_path.exists() {
            let config = if cfg_path.exists() { read_json(&cfg_path)? } else { Value::Dict(Dict::new()) };
            let template = if jinja_path.exists() {
                Some(std::fs::read_to_string(&jinja_path).map_err(|e| Error::io(&jinja_path, e))?)
            } else {
                config.get("chat_template").and_then(Value::as_str).map(str::to_string)
            };
            if let Some(template) = template.filter(|t| !t.is_empty()) {
                return Ok((config, template));
            }
        }
    }
    let config = read_json(&root.join("tokenizer_config.json"))?;
    match config.get("chat_template").and_then(Value::as_str) {
        Some(t) if !t.is_empty() => {
            let t = t.to_string();
            Ok((config, t))
        }
        _ => Err(Error::Value("The checkpoint must contain a string chat template.".into())),
    }
}

/// The model family of a checkpoint, by its config.json (or config.k8.json for a K4-MC Hy4 pack).
pub fn model_family(root: &Path) -> &'static str {
    let k4mc = std::fs::read_to_string(root.join("crucible_pack.json"))
        .ok()
        .and_then(|t| pyjson::loads(&t).ok())
        .is_some_and(|pack| pack.get("format").and_then(Value::as_str) == Some("hy4-exl3-mc"));
    let cfg_path = root.join(if k4mc { "config.k8.json" } else { "config.json" });
    let Some(config) = std::fs::read_to_string(cfg_path).ok().and_then(|t| pyjson::loads(&t).ok()) else {
        return "other";
    };
    let model_type = config.get("model_type").and_then(Value::as_str);
    if model_type == Some(inkling2::MODEL_TYPE) {
        return "inkling2";
    }
    if model_type == Some("hy_v4_flash") {
        return "hy4";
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
    Ok(match value.kind() {
        ValueKind::Undefined | ValueKind::None => Value::Null,
        ValueKind::Bool => Value::Bool(value.is_true()),
        ValueKind::Number if value.is_integer() => match value.as_i64() {
            Some(i) => Value::Int(i),
            None => Value::Big(value.to_string()),
        },
        ValueKind::Number => Value::Float(f64::try_from(value.clone())?),
        ValueKind::String => Value::str(value.as_str().unwrap_or_default()),
        ValueKind::Seq | ValueKind::Iterable => {
            Value::List(value.try_iter()?.map(|item| from_jinja(&item)).collect::<std::result::Result<_, _>>()?)
        }
        ValueKind::Map => {
            let mut d = Dict::new();
            for key in value.try_iter()? {
                let item = value.get_item(&key)?;
                let key = match key.as_str() {
                    Some(k) => k.to_string(),
                    None => py_str(&from_jinja(&key)?),
                };
                d.insert(key, from_jinja(&item)?);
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

/// Python str() of a template value.
fn py_text(value: &JValue) -> std::result::Result<String, minijinja::Error> {
    if value.is_undefined() {
        return Ok(String::new());
    }
    if let Some(s) = value.as_str() {
        return Ok(s.to_string());
    }
    Ok(py_str(&from_jinja(value)?))
}

fn strip_chars<'a>(text: &'a str, chars: Option<&str>) -> &'a str {
    match chars {
        None => pystr::strip(text),
        Some(set) => text.trim_matches(|c: char| set.contains(c)),
    }
}

fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    let syntax = minijinja::syntax::SyntaxConfig::builder()
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build()
        .expect("the default delimiters");
    env.set_syntax(syntax);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.set_formatter(|out, _state, value| {
        let text = py_text(value)?;
        out.write_str(&text).map_err(|e| minijinja::Error::new(ErrorKind::WriteFailure, e.to_string()))
    });
    env.add_function("raise_exception", |message: JValue| -> std::result::Result<JValue, minijinja::Error> {
        Err(minijinja::Error::new(ErrorKind::InvalidOperation, format!("{RAISE_MARKER}{}", py_text(&message)?)))
    });
    env.add_filter("tojson", |value: JValue, kwargs: Kwargs| -> std::result::Result<String, minijinja::Error> {
        let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
        let indent: Option<i64> = kwargs.get("indent")?;
        let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
        let separators: Option<JValue> = kwargs.get("separators")?;
        kwargs.assert_all_used()?;
        let mut options = DumpOptions::python(ensure_ascii.unwrap_or(false));
        if let Some(n) = indent {
            options.indent = Some(" ".repeat(usize::try_from(n).unwrap_or(0)));
            options.item_separator = ",".into();
        }
        if let Some(seps) = separators {
            let (item_sep, key_sep) = parse_json_separators(&seps)?;
            options.item_separator = item_sep;
            options.key_separator = key_sep;
        }
        options.sort_keys = sort_keys.unwrap_or(false);
        pyjson::dumps_with(&from_jinja(&value)?, &options)
            .map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))
    });
    env.add_filter("dictsort", |value: JValue, kwargs: Kwargs| -> std::result::Result<JValue, minijinja::Error> {
        let case_sensitive: bool = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(false);
        let by: String = kwargs.get::<Option<String>>("by")?.unwrap_or_else(|| "key".to_string());
        let reverse: bool = kwargs.get::<Option<bool>>("reverse")?.unwrap_or(false);
        kwargs.assert_all_used()?;
        dictsort_filter(&value, case_sensitive, &by, reverse)
    });
    env.add_filter("float", |value: JValue, default: Option<f64>| -> std::result::Result<JValue, minijinja::Error> {
        let fallback = default.unwrap_or(0.0);
        let num = match value.kind() {
            ValueKind::Bool => {
                if value.is_true() {
                    1.0
                } else {
                    0.0
                }
            }
            ValueKind::Number => f64::try_from(value).unwrap_or(fallback),
            ValueKind::String => value.as_str().and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(fallback),
            _ => fallback,
        };
        Ok(JValue::from(num))
    });
    env.add_filter("trim", |value: JValue, chars: Option<String>| -> std::result::Result<String, minijinja::Error> {
        Ok(strip_chars(&py_text(&value)?, chars.as_deref()).to_string())
    });
    env.add_filter("string", |value: JValue| -> std::result::Result<String, minijinja::Error> { py_text(&value) });
    env
}

fn parse_json_separators(seps: &JValue) -> std::result::Result<(String, String), minijinja::Error> {
    if !matches!(seps.kind(), ValueKind::Seq | ValueKind::Iterable) {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "tojson separators must be a 2-tuple of strings",
        ));
    }
    let items: Vec<JValue> = seps.try_iter()?.collect();
    if items.len() != 2 {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "tojson separators must have exactly 2 elements",
        ));
    }
    let (Some(item_sep), Some(key_sep)) = (items[0].as_str(), items[1].as_str()) else {
        return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "tojson separators must be strings"));
    };
    Ok((item_sep.to_string(), key_sep.to_string()))
}

fn dictsort_filter(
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
    enum SortKey {
        Text(String),
        Num(f64),
    }

    let mut entries: Vec<(JValue, JValue, SortKey)> = Vec::new();
    for k in value.try_iter()? {
        let v = value.get_item(&k)?;
        let target = if by_key { &k } else { &v };
        let sort_key = if target.kind() == ValueKind::Number {
            SortKey::Num(f64::try_from(target.clone()).unwrap_or(0.0))
        } else if target.kind() == ValueKind::Bool {
            SortKey::Num(if target.is_true() { 1.0 } else { 0.0 })
        } else {
            let text = py_text(target)?;
            SortKey::Text(if case_sensitive { text } else { text.to_lowercase() })
        };
        entries.push((k, v, sort_key));
    }
    entries.sort_by(|a, b| {
        let ord = match (&a.2, &b.2) {
            (SortKey::Num(x), SortKey::Num(y)) => x.total_cmp(y),
            (SortKey::Text(x), SortKey::Text(y)) => surrogates::py_cmp(x, y),
            (SortKey::Num(_), SortKey::Text(_)) => std::cmp::Ordering::Less,
            (SortKey::Text(_), SortKey::Num(_)) => std::cmp::Ordering::Greater,
        };
        if reverse {
            ord.reverse()
        } else {
            ord
        }
    });
    Ok(JValue::from(entries.into_iter().map(|(k, v, _)| JValue::from(vec![k, v])).collect::<Vec<_>>()))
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

/// template.ChatTemplate (Flash-Next, Qwen4, Hy4-flash, and Inkling 2).
pub struct ChatTemplate {
    env: Environment<'static>,
    pub qwen4: bool,
    pub hy4: bool,
    pub inkling2: bool,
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
        Ok(ChatTemplate {
            env,
            qwen4: family == "qwen4",
            hy4: family == "hy4",
            inkling2: family == "inkling2",
            special_tokens,
        })
    }

    /// ChatTemplate.render: messages are the normalized chat messages (api.chat_messages).
    pub fn render(&self, messages: &[Value], options: &RenderOptions) -> Result<String> {
        let (prepared, available) =
            prepare_chat_inputs(messages, &Value::List(options.tools.clone()), &options.tool_choice)?;
        let prepared = if self.inkling2 { inkling2::canonicalize_messages(&prepared)? } else { prepared };
        let reasoning_effort: Value = if self.inkling2 {
            inkling2::map_reasoning_effort(
                options.enable_thinking,
                options.effort_word.as_deref(),
                &options.reasoning_effort,
            )?
        } else if self.hy4 {
            let word = if !options.enable_thinking {
                "no_think"
            } else if matches!(options.effort_word.as_deref(), Some("xhigh" | "max")) {
                "max"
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
            let key = if self.hy4 { "preserved_thinking" } else { "preserve_thinking" };
            context.insert(key.into(), Value::Bool(preserve));
        }
        for (k, v) in &self.special_tokens {
            context.insert(k.clone(), v.clone());
        }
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
}
