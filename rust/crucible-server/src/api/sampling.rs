//! Normalize only generation controls. Do not copy prompts or expand arbitrary fields from a proxy.
use super::{BUDGET_FIELDS, OUTPUT_SAMPLING_FIELDS};
use crate::error::ApiError;
use crucible_chat::{value::py_eq, Dict, Value};

fn is_control(key: &str) -> bool {
    OUTPUT_SAMPLING_FIELDS.contains(&key)
        || BUDGET_FIELDS.contains(&key)
        || matches!(
            key,
            "seed" | "repeat_penalty" | "enable_thinking" | "think" | "reasoning_effort" | "chat_template_kwargs"
        )
        || matches!(key, "output_sampling" | "tool_sampling" | "think_moe_top_k" | "think_moe_alpha_norm")
}

pub(crate) fn adapter_field(key: &str) -> bool {
    is_control(key) || matches!(key, "extra_body" | "n" | "logprobs")
}

pub(crate) fn insert(out: &mut Dict, key: &str, value: &Value) -> Result<(), ApiError> {
    if value.is_null() {
        return Ok(());
    }
    if let Some(old) = out.get(key).filter(|v| !v.is_null()) {
        // Accept 1 and 1.0 for a real-valued field, but never let true stand in for 1.
        let real = OUTPUT_SAMPLING_FIELDS.contains(&key) && key != "top_k";
        let numeric = |v: &Value| matches!(v, Value::Int(_) | Value::Float(_));
        let same_type = match (old, value) {
            // Python equality also treats true and 1 as equal inside a control object.
            (Value::Dict(a), Value::Dict(b)) => {
                a.iter().all(|(k, v)| b.get(k).is_some_and(|w| v.type_name() == w.type_name()))
            }
            _ => std::mem::discriminant(old) == std::mem::discriminant(value),
        };
        if !(same_type || real && numeric(old) && numeric(value)) || !py_eq(old, value) {
            return Err(ApiError::param(format!("Conflicting values for {key}."), key));
        }
    } else {
        out.insert(key.into(), value.clone());
    }
    Ok(())
}

pub(crate) fn copy_controls(body: &Dict, out: &mut Dict) -> Result<(), ApiError> {
    for (key, value) in body {
        if adapter_field(key) {
            insert(out, key, value)?;
        }
    }
    Ok(())
}

/// OpenAI Python flattens extra_body. Some proxies forward the wrapper instead.
fn expanded(
    body: &Dict,
    include_top_objects: bool,
    recipe: Option<&crate::canon::Recipe>,
    rules: &mut Vec<String>,
) -> Result<Dict, ApiError> {
    let mut out = Dict::new();
    copy_controls(body, &mut out)?;
    // The adapters translate their own object schemas, including Responses reasoning.summary.
    const CHAT_OBJECTS: [&str; 2] = ["thinking", "reasoning"];
    if include_top_objects {
        for key in CHAT_OBJECTS {
            if let Some(value) = body.get(key) {
                insert(&mut out, key, value)?;
            }
        }
    }
    if let Some(recipe) = recipe {
        let has_tools = body.get("tools").and_then(Value::as_list).is_some_and(|t| !t.is_empty());
        recipe.apply(&mut out, has_tools, rules)?;
    }
    if let Some(extra) = out.shift_remove("extra_body") {
        let Value::Dict(fields) = extra else {
            return Err(ApiError::param("extra_body must be an object.", "extra_body"));
        };
        for (key, value) in fields {
            if !is_control(&key) && !CHAT_OBJECTS.contains(&key.as_str()) {
                return Err(ApiError::param("extra_body supports sampling and thinking controls only.", "extra_body"));
            }
            insert(&mut out, &key, &value)?;
        }
    }
    chat_objects(&mut out)?;
    if let Some(alias) = out.shift_remove("think") {
        let has_effort = out.get("reasoning_effort").is_some_and(|v| !v.is_null())
            || out
                .get("chat_template_kwargs")
                .and_then(Value::as_dict)
                .is_some_and(|kw| kw.get("reasoning_effort").is_some_and(|v| !v.is_null()));
        let has_enable = out.get("enable_thinking").is_some_and(|v| !v.is_null())
            || out
                .get("chat_template_kwargs")
                .and_then(Value::as_dict)
                .is_some_and(|kw| kw.get("enable_thinking").is_some_and(|v| !v.is_null()));
        match alias {
            Value::Null => {}
            // Open WebUI 0.14.2 leaks Ollama's default think: false alongside OpenAI
            // reasoning_effort. Do not silently disable thinking when reasoning_effort is set.
            Value::Bool(false) if has_effort && !has_enable => {}
            Value::Bool(enabled) => {
                insert(&mut out, "enable_thinking", &Value::Bool(enabled))?;
            }
            _ => {
                if let Some(level) = alias.as_str() {
                    let normalized = level.trim().to_ascii_lowercase();
                    if matches!(normalized.as_str(), "low" | "medium" | "high") {
                        insert(&mut out, "enable_thinking", &Value::Bool(true))?;
                        insert(&mut out, "reasoning_effort", &Value::str(normalized))?;
                    } else {
                        return Err(ApiError::param(
                            "think must be a boolean or one of low, medium, high.",
                            "think",
                        ));
                    }
                } else {
                    return Err(ApiError::param(
                        "think must be a boolean or one of low, medium, high.",
                        "think",
                    ));
                }
            }
        }
    }
    Ok(out)
}

/// Token counts depend on template switches, but never on sampling or token limits.
pub(crate) fn copy_prompt_controls(body: &Dict, out: &mut Dict) -> Result<(), ApiError> {
    let mut merged = Dict::new();
    for key in ["enable_thinking", "reasoning_effort", "chat_template_kwargs"] {
        if let Some(value) = out.get(key) {
            insert(&mut merged, key, value)?;
        }
    }
    copy_controls(body, &mut merged)?;
    let controls = expanded(&merged, false, None, &mut Vec::new())?;
    for key in ["enable_thinking", "reasoning_effort", "chat_template_kwargs"] {
        if let Some(value) = controls.get(key) {
            insert(out, key, value)?;
        }
    }
    Ok(())
}

pub(crate) fn controls(body: &Dict) -> Result<Dict, ApiError> {
    generation_controls(body, None, &mut Vec::new())
}

pub(super) fn generation_controls(
    body: &Dict,
    recipe: Option<&crate::canon::Recipe>,
    rules: &mut Vec<String>,
) -> Result<Dict, ApiError> {
    let mut out = expanded(body, true, recipe, rules)?;
    if let Some(alias) = out.shift_remove("repeat_penalty") {
        insert(&mut out, "repetition_penalty", &alias)?;
    }
    Ok(out)
}

fn chat_objects(out: &mut Dict) -> Result<(), ApiError> {
    if let Some(value) = out.shift_remove("reasoning") {
        let Some(reasoning) = value.as_dict().filter(|d| d.keys().all(|k| k == "effort")) else {
            return Err(ApiError::param("Use reasoning.effort for Chat Completions.", "reasoning"));
        };
        if let Some(effort) = reasoning.get("effort") {
            insert(out, "reasoning_effort", effort)?;
        }
    }
    if let Some(value) = out.shift_remove("thinking") {
        chat_switch(&value, out)?;
    }
    Ok(())
}

/// Pi's Z.AI transport sends the inverse of preserve_thinking.
fn chat_switch(value: &Value, out: &mut Dict) -> Result<(), ApiError> {
    let invalid = || {
        ApiError::param(
            "Use thinking.type enabled, adaptive, or disabled. Only enabled accepts budget_tokens. clear_thinking must be boolean.",
            "thinking",
        )
    };
    let fields = value.as_dict().ok_or_else(invalid)?;
    let mode = fields.get("type").and_then(Value::as_str);
    let enabled = match mode {
        Some("enabled" | "adaptive") => true,
        Some("disabled") => false,
        _ => return Err(invalid()),
    };
    if fields.keys().any(|k| !matches!(k.as_str(), "type" | "clear_thinking" | "budget_tokens")) {
        return Err(invalid());
    }
    if let Some(budget) = fields.get("budget_tokens") {
        if mode != Some("enabled") {
            return Err(invalid());
        }
        insert(out, "max_thinking_tokens", budget)?;
    }
    insert(out, "enable_thinking", &Value::Bool(enabled))?;
    if let Some(clear) = fields.get("clear_thinking").filter(|v| !v.is_null()) {
        let Value::Bool(clear) = clear else { return Err(invalid()) };
        let kwargs = out.entry("chat_template_kwargs".into()).or_insert_with(|| Value::Dict(Dict::new()));
        let Value::Dict(kwargs) = kwargs else { return Err(invalid()) };
        insert(kwargs, "preserve_thinking", &Value::Bool(!clear))?;
    }
    Ok(())
}
