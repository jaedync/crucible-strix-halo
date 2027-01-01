use super::{history, Channel, Tokenizer, Version};
use crate::tools::{output::ToolRequest, schema};
use crate::{pyjson, Error, Result, Value};

#[derive(Clone, Copy, Debug, Default)]
pub struct Options<'a> {
    pub thinking: Option<bool>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub response_format: Option<&'a Value>,
}

impl<'a> Options<'a> {
    fn effort(self, version: Version) -> Result<Option<&'a str>> {
        let mut enabled = None;
        for flag in
            [self.thinking, self.enable_thinking, self.reasoning_effort.map(|e| e != "none")].into_iter().flatten()
        {
            if enabled.replace(flag).is_some_and(|old| old != flag) {
                return Err(invalid("Conflicting thinking controls"));
            }
        }
        if enabled == Some(false) {
            return Ok(None);
        }
        let effort = self.reasoning_effort.unwrap_or("max");
        match effort {
            "low" | "high" | "max" => Ok(Some(effort)),
            "medium" if version == Version::K31Pro => Ok(Some(effort)),
            _ => Err(invalid("Unsupported reasoning effort")),
        }
    }
}

/// Indices refer to the request as received, before reordering tool results.
#[derive(Debug, PartialEq, Eq)]
pub struct MediaSource {
    pub message_index: usize,
    pub part_index: usize,
}

#[derive(Debug)]
pub struct Prompt {
    pub ids: Vec<u32>,
    pub initial_channel: Channel,
    pub stop_ids: Vec<u32>,
    pub media_order: Vec<MediaSource>,
    /// The output parser needs both initial and in-history tool declarations.
    pub active_tools: ToolRequest,
}

pub(super) fn invalid(s: &str) -> Error {
    Error::Value(s.into())
}

pub(super) fn json(value: &Value, sorted: bool) -> Result<String> {
    schema::json_value(value, false, 0).map_err(|e| invalid(&e.to_string()))?;
    let fmt = pyjson::DumpOptions { sort_keys: sorted, ..pyjson::DumpOptions::compact() };
    pyjson::dumps_with(value, &fmt).map_err(|e| invalid(&e.to_string()))
}

pub(super) struct Writer<'a> {
    tk: &'a Tokenizer,
    prompt: Prompt,
}
impl Writer<'_> {
    pub(super) fn text(&mut self, s: &str) -> Result<()> {
        self.tk.ordinary(s, &mut self.prompt.ids)
    }

    // Attribute fragments have separate BPE boundaries, including the quotes.
    pub(super) fn open(&mut self, name: &str, attrs: &[(&str, &str)]) -> Result<()> {
        self.prompt.ids.push(self.tk.open);
        self.text(name)?;
        for (key, value) in attrs {
            self.text(&format!(" {key}"))?;
            self.text("=\"")?;
            self.text(&value.replace('&', "&amp;").replace('"', "&quot;"))?;
            self.text("\"")?;
        }
        self.prompt.ids.push(self.tk.sep);
        Ok(())
    }
    pub(super) fn close(&mut self, name: &str) -> Result<()> {
        self.prompt.ids.push(self.tk.close);
        self.text(name)?;
        self.prompt.ids.push(self.tk.sep);
        if name == "message" {
            self.prompt.ids.push(self.tk.end);
        }
        Ok(())
    }
    pub(super) fn image(&mut self, message_index: usize, part_index: usize) -> Result<()> {
        let id = self.tk.profile.media_id.ok_or_else(|| invalid("Unresolved media mapping"))?;
        self.prompt.ids.push(id);
        self.prompt.media_order.push(MediaSource { message_index, part_index });
        Ok(())
    }
    pub(super) fn thinking(&self) -> bool {
        self.prompt.initial_channel == Channel::Think
    }

    // These control bodies are independent instructions, not checkpoint prose.
    fn control(&mut self, kind: &str, body: &str) -> Result<()> {
        self.open("message", &[("role", "system"), ("type", kind)])?;
        self.text(body)?;
        self.close("message")
    }
    pub(super) fn extend_tools(&mut self, tools: &[Value]) {
        self.prompt.active_tools.tools.extend_from_slice(tools);
    }
    pub(super) fn declare(&mut self, tools: &Value, dynamic: bool) -> Result<()> {
        let heading = if dynamic { "Additional tools" } else { "Available tools" };
        self.control("tool-declare", &format!("{heading}:\n{}", json(tools, true)?))
    }
    fn format(&mut self, fmt: &Value) -> Result<()> {
        let body = match fmt.get("type").unwrap_or(fmt).as_str() {
            Some("text") => return Ok(()),
            Some("json_object") => "Return a JSON object only.".to_owned(),
            Some("json_schema") => {
                let wrapper = fmt.get("json_schema").ok_or_else(|| invalid("Missing JSON schema"))?;
                let schema = wrapper.get("schema").or_else(|| wrapper.get("json_schema")).unwrap_or(wrapper);
                if !matches!(schema, Value::Dict(_) | Value::Bool(_)) {
                    return Err(invalid("Invalid response schema"));
                }
                format!("Return only JSON that matches this schema:\n{}", json(schema, true)?)
            }
            _ => return Err(invalid("Unsupported response format")),
        };
        self.control("response-format", &body)
    }
}

/// Render OpenAI-style messages. Pass the initial declarations in the request.
/// A system message with a tools list adds declarations at its history position.
pub fn render(tk: &Tokenizer, messages: &[Value], request: &ToolRequest, options: Options<'_>) -> Result<Prompt> {
    let effort = options.effort(tk.profile.version)?;
    let initial_channel = if effort.is_some() { Channel::Think } else { Channel::Response };
    schema::json_value(&request.tool_choice, false, 0).map_err(|e| invalid(&e.to_string()))?;
    let mut declared = super::arguments::Declarations::default();
    declared.add(&request.tools).map_err(|e| invalid(&e.to_string()))?;
    let mut w = Writer {
        tk,
        prompt: Prompt {
            initial_channel,
            ids: vec![],
            stop_ids: tk.profile.stop_ids.clone(),
            media_order: vec![],
            active_tools: request.clone(),
        },
    };
    if !request.tools.is_empty() {
        w.declare(&Value::List(request.tools.clone()), false)?;
    }
    if let Some(level) = effort {
        w.control("thinking-effort", &format!("Use reasoning effort: {level}."))?;
    }
    history::write(&mut w, messages, &mut declared)?;
    declared.check_choice(request).map_err(|e| invalid(&e.to_string()))?;
    match request.tool_choice.as_str() {
        Some("required") => w.control("tool-choice", "Tool use is required. Call a listed tool.")?,
        Some("none") if !declared.is_empty() => w.control("tool-choice", "Use none of the listed tools.")?,
        // The reference grammar can force a named function. Without that
        // grammar, the model needs the selection in the prompt itself.
        None if request.choice_name().is_some() && !request.constraint => {
            let selection = json(&request.tool_choice, true)?;
            w.control("tool-choice", &format!("Call only the selected function: {selection}"))?;
        }
        _ => (),
    }
    if let Some(fmt) = options.response_format {
        w.format(fmt)?;
    }
    w.open("message", &[("role", "assistant")])?;
    w.open(if w.thinking() { "think" } else { "response" }, &[])?;
    Ok(w.prompt)
}
