use super::arguments::{Declarations, Pending};
use super::tags::{invalid, Tag};
use super::Channel;
use super::Delta;
use crate::tools::{malformed, output::ToolRequest, schema::WorkBudget, ToolResult};

// A prefilled thought may really be a response with a missing opener. No
// other state can reclassify text that has already arrived.
enum Phase {
    Idle,
    Prefilled(String),
    Think,
    AfterThink,
    Response,
    AfterResponse,
    Tools,
    Call(Pending),
    Argument(Pending, String, String, String),
    Json(Pending, String),
    AfterTools,
    Stopped,
}

pub(super) struct Channels {
    phase: Phase,
    pub(super) live: bool,
    calls: Vec<super::Call>,
    budget: WorkBudget,
}

impl Channels {
    pub fn new(start: Channel) -> Self {
        let phase = match start {
            Channel::Idle => Phase::Idle,
            Channel::Think => Phase::Prefilled(String::new()),
            Channel::Response => Phase::Response,
        };
        Self { phase, live: false, calls: Vec::new(), budget: WorkBudget::new() }
    }
    pub fn stopped(&self) -> bool {
        matches!(self.phase, Phase::Stopped)
    }
    pub fn text(&mut self, s: &str, out: &mut Delta) -> ToolResult<()> {
        match &mut self.phase {
            Phase::Prefilled(body) => {
                body.push_str(s);
                if self.live {
                    out.reasoning_content.push_str(s);
                }
            }
            Phase::Argument(_, _, _, body) | Phase::Json(_, body) => body.push_str(s),
            Phase::AfterResponse => (),
            Phase::Idle | Phase::AfterThink if s.trim().is_empty() => (),
            Phase::Think => out.reasoning_content.push_str(s),
            Phase::Response => out.content.push_str(s),
            Phase::Idle | Phase::AfterThink => {
                self.phase = Phase::Response;
                out.content.push_str(s);
            }
            _ if s.trim().is_empty() => (),
            _ => return Err(malformed("Unexpected text outside a channel.", "unexpected_text")),
        }
        Ok(())
    }
    pub(super) fn resolve(&mut self, answer: bool, out: &mut Delta) {
        if let Phase::Prefilled(text) = &mut self.phase {
            if answer {
                if self.live {
                    // A streaming consumer can replace its provisional field.
                    // Only a prefilled channel can produce this correction.
                    out.replace_reasoning = true;
                    out.reasoning_content.clear();
                }
                out.content.push_str(text);
            } else if !self.live {
                out.reasoning_content.push_str(text);
            }
        }
    }
    pub fn stop(&mut self, out: &mut Delta) -> ToolResult<()> {
        self.resolve(false, out);
        self.check_complete()?;
        self.phase = Phase::Stopped;
        Ok(())
    }
    fn check_complete(&self) -> ToolResult<()> {
        if matches!(self.phase, Phase::Call(_) | Phase::Argument(..) | Phase::Json(..))
            || (matches!(self.phase, Phase::Tools) && self.calls.is_empty())
        {
            return Err(malformed("Incomplete XTML tool call.", "incomplete_call"));
        }
        Ok(())
    }
    pub fn finish(&mut self, request: &ToolRequest, reason: &str, out: &mut Delta) -> ToolResult<String> {
        self.resolve(false, out);
        // A stop on the last permitted token still completes the message.
        let reason = if reason == "length" && self.stopped() { "stop" } else { reason };
        if reason != "length" {
            self.check_complete()?;
            if self.calls.is_empty()
                && (request.choice_name().is_some() || request.tool_choice.as_str() == Some("required"))
            {
                return Err(malformed("The required call is missing.", "tool_choice"));
            }
        }
        // A later call can invalidate the group. Publish it atomically so chunk
        // boundaries cannot change which calls a client can execute.
        out.tool_calls = std::mem::take(&mut self.calls);
        Ok(match reason {
            "" | "stop" | "eos" if !out.tool_calls.is_empty() => "tool_calls",
            "" | "eos" => "stop",
            other => other,
        }
        .into())
    }

    pub fn tag(&mut self, tag: Tag, r: &ToolRequest, declared: &Declarations<'_>, out: &mut Delta) -> ToolResult<()> {
        use Phase::*;
        if matches!(tag, Tag::EndMessage) {
            return self.stop(out);
        }
        if matches!(tag, Tag::Unknown) && matches!(self.phase, Think | Prefilled(_)) {
            return Ok(());
        }
        self.resolve(matches!(tag, Tag::EndResponse), out);
        let old = std::mem::replace(&mut self.phase, Stopped);
        self.phase = match (old, tag) {
            (Idle | Prefilled(_), Tag::Think) => Think,
            (Think | Prefilled(_), Tag::EndThink) => AfterThink,
            // Missing-close recovery applies only to a prompt-opened channel.
            // A tool example in an explicit thought is not an executable call.
            (Think, _) => Think,
            (Idle | Prefilled(_) | AfterThink | Response, Tag::Response) => Response,
            (Response | Prefilled(_), Tag::EndResponse) => AfterResponse,
            (Idle | Prefilled(_) | AfterThink | Response | AfterResponse, Tag::Tools) => Tools,
            (Tools, Tag::EndTools) if !self.calls.is_empty() => AfterTools,
            // Some prefilled outputs close the thought after the tools block.
            (AfterTools, Tag::EndThink) => AfterTools,
            (Tools, Tag::Call { name, position }) => {
                declared.check_call(r, &name, self.calls.len(), position)?;
                Call(Pending::new(name))
            }
            (Call(call), Tag::Argument { key, kind }) => Argument(call, key, kind, String::new()),
            (Argument(mut call, key, kind, body), Tag::EndArgument) => {
                call.insert(key, &kind, body)?;
                Call(call)
            }
            (Call(call), Tag::Json) => Json(call, String::new()),
            (Json(mut call, body), Tag::EndJson) => {
                call.object(&body)?;
                Call(call)
            }
            (Call(call), Tag::EndCall) => {
                self.calls.push(call.finish(declared, &mut self.budget, self.calls.len())?);
                Tools
            }
            _ => return Err(invalid()),
        };
        Ok(())
    }
}
