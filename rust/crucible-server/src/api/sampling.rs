//! Normalize only generation controls. Do not copy prompts or expand arbitrary fields from a proxy.
use super::{BUDGET_FIELDS, OUTPUT_SAMPLING_FIELDS};
use crate::error::ApiError;
use crucible_chat::{value::py_eq, Dict, Value};

fn is_control(key: &str) -> bool {
    OUTPUT_SAMPLING_FIELDS.contains(&key)
        || BUDGET_FIELDS.contains(&key)
        || matches!(key, "seed" | "repeat_penalty" | "enable_thinking" | "reasoning_effort" | "chat_template_kwargs")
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
        let same_type = std::mem::discriminant(old) == std::mem::discriminant(value);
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
fn expanded(body: &Dict) -> Result<Dict, ApiError> {
    let mut out = Dict::new();
    copy_controls(body, &mut out)?;
    if let Some(extra) = out.shift_remove("extra_body") {
        let Value::Dict(fields) = extra else {
            return Err(ApiError::param("extra_body must be an object.", "extra_body"));
        };
        for (key, value) in fields {
            if !is_control(&key) {
                return Err(ApiError::param("extra_body supports sampling and thinking controls only.", "extra_body"));
            }
            insert(&mut out, &key, &value)?;
        }
    }
    Ok(out)
}

/// Token counts depend on template switches, but never on sampling or token limits.
pub(crate) fn copy_prompt_controls(body: &Dict, out: &mut Dict) -> Result<(), ApiError> {
    let controls = expanded(body)?;
    for key in ["enable_thinking", "reasoning_effort", "chat_template_kwargs"] {
        if let Some(value) = controls.get(key) {
            insert(out, key, value)?;
        }
    }
    Ok(())
}

pub(crate) fn controls(body: &Dict) -> Result<Dict, ApiError> {
    let mut out = expanded(body)?;
    if let Some(alias) = out.shift_remove("repeat_penalty") {
        insert(&mut out, "repetition_penalty", &alias)?;
    }
    if let Some(value) = body.get("reasoning").filter(|v| !v.is_null()) {
        let Some(reasoning) = value.as_dict().filter(|d| d.keys().all(|k| k == "effort")) else {
            return Err(ApiError::param("Use reasoning.effort for Chat Completions.", "reasoning"));
        };
        if let Some(effort) = reasoning.get("effort") {
            insert(&mut out, "reasoning_effort", effort)?;
        }
    }
    if let Some(value) = body.get("thinking").filter(|v| !v.is_null()) {
        chat_switch(value, &mut out)?;
    }
    Ok(out)
}

/// Pi's Z.AI transport sends the inverse of preserve_thinking.
fn chat_switch(value: &Value, out: &mut Dict) -> Result<(), ApiError> {
    let invalid = || ApiError::param("Use thinking.type enabled or disabled and optional clear_thinking.", "thinking");
    let fields = value.as_dict().ok_or_else(invalid)?;
    if fields.keys().any(|k| !matches!(k.as_str(), "type" | "clear_thinking")) {
        return Err(invalid());
    }
    let enabled = match fields.get("type").and_then(Value::as_str) {
        Some("enabled") => true,
        Some("disabled") => false,
        _ => return Err(invalid()),
    };
    insert(out, "enable_thinking", &Value::Bool(enabled))?;
    if let Some(clear) = fields.get("clear_thinking").filter(|v| !v.is_null()) {
        let Value::Bool(clear) = clear else { return Err(invalid()) };
        let kwargs = out.entry("chat_template_kwargs".into()).or_insert_with(|| Value::Dict(Dict::new()));
        let Value::Dict(kwargs) = kwargs else { return Err(invalid()) };
        insert(kwargs, "preserve_thinking", &Value::Bool(!clear))?;
    }
    Ok(())
}
