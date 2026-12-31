//! The chat that a prompt renders: that of a request, or a probe with one changed message or another tool list.
use super::system_prompt::with_system_prompt;
use super::*;

/// The messages and tools that a probe renders in place of those of its request. A probe changes one message of a long
/// chat, so it borrows the others.
pub(super) struct ProbeChat<'a> {
    pub(super) messages: Vec<Cow<'a, Value>>,
    /// None: the tools of the request.
    pub(super) tools: Option<&'a [Value]>,
}

impl<'a> ProbeChat<'a> {
    pub(super) fn of(messages: &'a [Value]) -> Self {
        Self { messages: messages.iter().map(Cow::Borrowed).collect(), tools: None }
    }
}

impl<'a> From<Vec<Cow<'a, Value>>> for ProbeChat<'a> {
    fn from(messages: Vec<Cow<'a, Value>>) -> Self {
        Self { messages, tools: None }
    }
}

/// The messages that a prompt renders: those of the probe, or of the request, with the system prompt text.
pub(super) fn chat_messages<'a>(
    request: &'a Request,
    probe: Option<&'a ProbeChat<'_>>,
    system_prompt: Option<&str>,
) -> Vec<Cow<'a, Value>> {
    let messages = match probe {
        Some(probe) => probe.messages.iter().map(|message| Cow::Borrowed(message.as_ref())).collect(),
        None => request.messages.iter().map(Cow::Borrowed).collect(),
    };
    with_system_prompt(messages, system_prompt)
}

/// The tools that a prompt renders.
pub(super) fn chat_tools<'a>(request: &'a Request, probe: Option<&'a ProbeChat<'_>>) -> &'a [Value] {
    probe.and_then(|probe| probe.tools).unwrap_or_else(|| NativeTokenizer::tools_of(request))
}

/// The tools that a prompt shows to the model.
pub(super) fn advertised_tools<'a>(request: &'a Request, probe: Option<&'a ProbeChat<'_>>) -> &'a [Value] {
    if request.tool_choice.as_str() == Some("none") {
        return &[];
    }
    chat_tools(request, probe)
}
