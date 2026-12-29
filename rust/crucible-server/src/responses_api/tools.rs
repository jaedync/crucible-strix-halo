//! The function tools of a /v1/responses body: the functions in the order of the chat body, the `allowed_tools` choice
//! and the tools of the reply.
use super::{cached_web_search, fail, keys_within};
use crate::error::ApiError;
use crate::request::Request;
use crucible_chat::{Dict, Value};
use std::collections::{HashMap, HashSet};

/// The function definitions of a checked `tools` list, each with its namespace, in the order of chat_tools.
pub(crate) fn functions(tools: &[Value]) -> impl Iterator<Item = (Option<&str>, &Value)> {
    tools.iter().filter(|tool| !cached_web_search(tool)).flat_map(|tool| {
        let members = tool.get("tools").and_then(Value::as_list);
        let namespace = members.and_then(|_| tool.get("name")).and_then(Value::as_str);
        members.unwrap_or(std::slice::from_ref(tool)).iter().map(move |function| (namespace, function))
    })
}

/// tool_choice allowed_tools: the functions that the model can call, by the names that the client gave them.
pub(crate) struct AllowedTools<'a> {
    pub(crate) mode: &'a str,
    names: HashSet<(Option<&'a str>, &'a str)>,
}

impl<'a> AllowedTools<'a> {
    /// None: the choice has another type. The errors name the place and never the client's value.
    pub(crate) fn read(choice: Option<&'a Value>) -> Result<Option<Self>, ApiError> {
        let Some(Value::Dict(choice)) = choice else { return Ok(None) };
        if choice.get("type").and_then(Value::as_str) != Some("allowed_tools") {
            return Ok(None);
        }
        if !keys_within(choice, &["type", "mode", "tools"]) {
            return Err(fail("tool_choice allowed_tools supports mode and tools only.", "tool_choice"));
        }
        let Some(mode) = choice.get("mode").and_then(Value::as_str).filter(|mode| ["auto", "required"].contains(mode))
        else {
            return Err(fail("tool_choice.mode must be auto or required.", "tool_choice.mode"));
        };
        let names = choice.get("tools").and_then(Value::as_list).filter(|tools| !tools.is_empty());
        let names = names.and_then(|tools| tools.iter().map(Self::name).collect::<Option<HashSet<_>>>());
        let Some(names) = names else {
            return Err(fail(
                "tool_choice.tools must be a nonempty list of functions, each with type function, name, and namespace \
                 if it has one.",
                "tool_choice.tools",
            ));
        };
        Ok(Some(AllowedTools { mode, names }))
    }

    /// The allowed tools of a choice that chat_body accepted.
    pub(crate) fn of(choice: Option<&'a Value>) -> Option<Self> {
        Self::read(choice).unwrap_or_default()
    }

    fn name(tool: &'a Value) -> Option<(Option<&'a str>, &'a str)> {
        let tool = tool.as_dict().filter(|tool| keys_within(tool, &["type", "name", "namespace"]))?;
        let namespace = match tool.get("namespace") {
            None | Some(Value::Null) => None,
            Some(namespace) => Some(namespace.as_str()?),
        };
        let name = tool.get("name").and_then(Value::as_str)?;
        (tool.get("type").and_then(Value::as_str) == Some("function")).then_some((namespace, name))
    }

    pub(crate) fn takes(&self, namespace: Option<&str>, function: &Value) -> bool {
        function.get("name").and_then(Value::as_str).is_some_and(|name| self.names.contains(&(namespace, name)))
    }

    /// The allowed ones of the chat tools, in the declared order. `sent`: the client's tools; chat_tools made `chat`
    /// from them.
    pub(super) fn filter(&self, sent: &[Value], chat: Vec<Value>) -> Result<Vec<Value>, ApiError> {
        let mut found = HashSet::new();
        let kept = functions(sent)
            .zip(chat)
            .filter(|((namespace, function), _)| {
                let takes = self.takes(*namespace, function);
                if takes {
                    found.insert((*namespace, function.get("name").and_then(Value::as_str)));
                }
                takes
            })
            .map(|(_, tool)| tool)
            .collect();
        if found.len() != self.names.len() {
            return Err(fail("tool_choice.tools names a function that is not in tools.", "tool_choice.tools"));
        }
        Ok(kept)
    }
}

/// Walk the original definitions in the same order as chat_tools. Echo the applied strict flags on the functions,
/// not their containers. Only advertised aliases can map back to a namespace: never split a model-generated name.
pub(super) fn prepare_tools(body: &mut Dict, request: &Request) -> HashMap<String, (String, String)> {
    let mut aliases = HashMap::new();
    let choice = body.get("tool_choice").cloned();
    let allowed = AllowedTools::of(choice.as_ref());
    let Some(Value::List(tools)) = body.get_mut("tools") else {
        return aliases;
    };
    // The response advertises only the tools that the model could use.
    tools.retain(|tool| !cached_web_search(tool));
    let mut chat = request.tools.iter();
    for tool in tools {
        let (namespace, functions) = match tool {
            Value::Dict(group) if group.contains_key("tools") => {
                let name = group.get("name").and_then(Value::as_str).map(str::to_owned);
                let Some(Value::List(members)) = group.get_mut("tools") else { continue };
                (name, members.as_mut_slice())
            }
            _ => (None, std::slice::from_mut(tool)),
        };
        for function in functions {
            // The chat request has no tool for a function outside allowed_tools: its flag is the client's own.
            let sent = allowed.as_ref().is_none_or(|only| only.takes(namespace.as_deref(), function));
            let flat = if sent { chat.next().and_then(|flat| flat.get("function")) } else { None };
            let Value::Dict(function) = function else { continue };
            if sent && flat.is_none() {
                continue;
            }
            let strict = flat.map_or(function.get("strict"), |flat| flat.get("strict"));
            let strict = matches!(strict, Some(Value::Bool(true)));
            function.insert("strict".into(), Value::Bool(strict));
            if let (Some(ns), Some(Value::Str(name)), Some(Value::Str(alias))) =
                (&namespace, function.get("name"), flat.and_then(|flat| flat.get("name")))
            {
                aliases.insert(alias.clone(), (ns.clone(), name.clone()));
            }
        }
    }
    aliases
}
