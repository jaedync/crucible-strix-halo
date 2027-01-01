//! server/response.py CompletionResponse: the chat and completion replies (JSON and SSE) from the engine tokens.
mod choices;
mod inkling;
mod muse_glimmer;
mod retry;
mod tool_loop;
pub(crate) use choices::ChoiceEnd;
use crate::dict;
use crate::error::{ApiError, Fail, Res};
use crate::pyval::{ints, py_len, py_slice_from, uuid4_hex, wall_time};
use crate::request::Request;
use crate::service::Service;
use crate::stop::StopSequences;
use crate::structured::implicit::requested;
use crate::traits::StreamState;
use crate::wire::{OutView, Sink, Wire};
use crucible_chat::thinking::{ThinkCap, ThinkSplitter, END as THINK_END};
use crucible_chat::tools::hy4::THINK_END as HY4_THINK_END;
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_chat::tools::{CallForms, ToolError};
use crucible_chat::{Dict, Value};

/// A tool parser failure as the Python original raises it.
pub fn tool_fail(error: ToolError) -> Fail {
    match error {
        ToolError::Malformed { message, code } => Fail::Api(ApiError {
            code: Some(code.to_string()),
            ..ApiError::status(format!("Malformed model tool call: {message}"), 502)
        }),
        ToolError::Api(m) => Fail::Api(ApiError::new(m)),
        ToolError::Value(m) => Fail::unexpected("ValueError", &m),
        ToolError::Type(m) => Fail::unexpected("TypeError", &m),
        ToolError::Stopped => Fail::unexpected("Stopped", "tool_stream"),
        ToolError::Escape(m) => Fail::unexpected(m.split(':').next().unwrap_or("Exception"), &m),
    }
}

/// Keep the tool-call fallback fields and the thinking close of the chat usage in the usage of another API.
pub(crate) fn copy_fallback(chat_usage: &Value, usage: &mut Value) {
    let Value::Dict(usage) = usage else { return };
    for key in ["tool_call_fallback", "tool_call_invalid"] {
        if let Some(value) = chat_usage.get(key) {
            usage.insert(key.into(), value.clone());
        }
    }
    let details = chat_usage.get("completion_tokens_details");
    for key in [
        "tool_call_retried",
        "tool_call_discarded_tokens",
        "reasoning_closed_at",
        "reasoning_closed_by",
        "reasoning_skipped_by",
    ] {
        if let Some(value) = details.and_then(|d| d.get(key)) {
            usage.insert(key.into(), value.clone());
        }
    }
}

/// response.scoring_field
pub fn scoring_field(request: &Request, token: i64, scores: &Value) -> Res<Value> {
    let bad = || Fail::Api(ApiError::status("The engine returned an invalid logprobs list.", 500));
    let list = scores.as_list().ok_or_else(bad)?;
    if list.is_empty() || list.len() > 20 {
        return Err(bad());
    }
    let mut top = vec![];
    for pair in list {
        let p = pair.as_list().ok_or_else(bad)?;
        if p.len() != 2 {
            return Err(bad());
        }
        let Value::Int(id) = p[0] else { return Err(bad()) };
        let lp = match &p[1] {
            Value::Int(i) => Value::Int(*i),
            Value::Float(f) if f.is_finite() => Value::Float(*f),
            _ => return Err(bad()),
        };
        top.push((id, lp));
    }
    let chosen = top.iter().find(|(id, _)| *id == token).map(|(_, lp)| lp.clone()).unwrap_or(Value::Null);
    let n = request.top_logprobs.max(1) as usize;
    let entries: Vec<Value> =
        top.iter().take(n).map(|(id, lp)| Value::Dict(dict! {"token_id" => *id, "logprob" => lp.clone()})).collect();
    Ok(Value::Dict(dict! {"content" => vec![Value::Dict(dict! {
        "token_id" => token, "logprob" => chosen, "top_logprobs" => Value::List(entries)
    })]}))
}

pub struct CompletionResponse {
    pub request: Request,
    pub prompt_count: i64,
    pub base: Dict,
    text_frame: String,
    pub stream: StreamState,
    pub ids: Vec<i64>,
    pub text: String,
    pub raw_text: String,
    /// Characters of content sent (Python len).
    pub displayed: usize,
    pub scores: Option<Value>,
    pub stop_filter: StopSequences,
    pub tools: Option<ToolOutput>,
    pub think: ThinkSplitter,
    deepseek_dsml_id: Option<u32>,
    inkling: Option<Box<crucible_chat::inkling2::Inkling2StreamParser>>,
    muse_glimmer: Option<Box<crucible_chat::muse_glimmer::MuseGlimmerStreamParser>>,
    nemochonk: Option<Box<crucible_chat::nemochonk::Parser>>,
    /// Whether the prompt prefilled `[THINK][/THINK]` (thinking off), so the reply memory remembers the pair.
    thinking_off_prefill: bool,
    /// The reason code of a native call group that went out as content.
    native_invalid: Option<&'static str>,
    /// Native calls wait for validation. Retain their positions in the visible text for the two wire formats.
    native_sites: Vec<usize>,
    /// Byte offsets of a thought that starts after answer text, for the whole Responses reply.
    reasoning_sites: Vec<(usize, usize)>,
    /// The runs of the Inkling prose after its first call (NativeCalls::plain), and the stop strings in the latest run.
    held_prose: Vec<String>,
    held_stop: StopSequences,
    held_run: usize,
    pub reasoning_tokens: i64,
    pub closed: Option<ThinkCap>,
    pub end_of_turn_kept: [i64; 2],
    pub end_of_turn_at: Option<usize>,
    pub reasoning_calls: Option<String>,
    pub token_time: Value,
    pub headers_sent: bool,
    pub(crate) adapted: Option<String>,
    pub message: Option<Value>,
    pub sink: Option<Box<dyn Sink>>,
    pub flavor: Flavor,
    pub stream_tool_calls: bool,
    pub whole: bool,
    /// A reply that is one malformed call can still get a retry, so its text waits for the end of the output.
    retry: bool,
    /// Answer text or a call delta blocks a retry. A native retry retains leading whitespace.
    answered: bool,
    /// The IDs before the answer: the closed thought and the blank text after it.
    pub(crate) answer_from: usize,
    /// The client already has the deltas of these tokens.
    muted: bool,
    /// The tokens that a tool-call retry dropped, if one ran.
    pub(crate) retried: Option<i64>,
    /// This reply is one choice of a reply with n > 1.
    place: Option<choices::Place>,
    /// True when the engine ended generation due to max_tokens (distinct from streamed tool fallback).
    upstream_truncated: bool,
    pub(crate) capture_finish: u8,
    /// The parts of the output that are complete or went out. A new part starts the tool loop guard again.
    call_parts: usize,
    /// The tool loop guard ended the generation inside a held call.
    pub(crate) looped: bool,
}

/// A parsed reply that did not go out yet.
pub(crate) struct Conclusion {
    message: Value,
    deltas: Vec<Value>,
    reason: String,
    /// Reasoning that the parser held until the end.
    reasoning_tail: String,
    full_text: String,
    native_cut: bool,
    /// The bytes of full_text that a failed native call group takes at its end.
    native_failed: Option<usize>,
}

/// What a native JSON parser found at the end of the output.
struct NativeCalls {
    /// The complete group, or the fixed reason code of its first fault.
    calls: Result<Vec<Value>, &'static str>,
    /// The model's text of the group. It becomes content when the reply cannot use the calls.
    held: String,
    /// The held text that is content when the group does not fail, in runs with a call between them. The first run
    /// continues the answer. A stop string is in one run: the client does not see the text of two runs as one.
    plain: Vec<String>,
    eos_seen: bool,
}

const ADAPTED_HEADER: &str = "X-Crucible-Adapted";

pub const KEPT_REASONING: usize = 0;
pub const KEPT_TOOL_CALL: usize = 1;

/// The tool-call parser and think end tag of the tokenizer's family (CompletionResponse.__init__): Hy4-flash, Qwen4,
/// DeepSeek-V4.1, and GLM-5.3-Flash use their own parsers; Hy4-flash closes its reasoning with hy4_format.THINK_END.
pub fn family_parsers(hy4: bool, qwen4: bool) -> (Flavor, &'static str) {
    family_parsers_for(hy4, qwen4, false, false)
}

pub fn family_parsers_for(hy4: bool, qwen4: bool, glm5next: bool, deepseekv41: bool) -> (Flavor, &'static str) {
    if hy4 {
        (Flavor::Hy4, HY4_THINK_END)
    } else if deepseekv41 {
        (Flavor::DeepseekV41, THINK_END)
    } else if glm5next {
        (Flavor::Glm5Next, THINK_END)
    } else if qwen4 {
        (Flavor::Qwen4, THINK_END)
    } else {
        (Flavor::Checkpoint, THINK_END)
    }
}

/// Whether `CompletionResponse` must arm `ThinkSplitter`. GLM-5.3-Flash's `chat_template.jinja`
/// unconditionally appends `<|assistant|><think>` even when `enable_thinking == false` (mapped to
/// `Reasoning Effort: Low`), so `ThinkSplitter` stays armed on chat requests for `glm5next`.
pub fn should_split_thinking(chat: bool, enable_thinking: bool, glm5next: bool) -> bool {
    chat && (enable_thinking || glm5next)
}

pub(crate) fn opens_thinking(request: &Request, glm5next: bool) -> bool {
    request.in_thinking != Some(false)
        && should_split_thinking(request.kind == "chat", request.enable_thinking, glm5next)
}

/// Keep stop strings active unless a forced-call or triggered_suffix grammar owns the stop boundary.
fn stop_strings(request: &Request) -> Vec<String> {
    let Some(constraint) = requested(request) else {
        return request.stop.clone();
    };
    if crate::structured::nemochonk::is_tool_token_mask(constraint) {
        return request.stop.clone();
    }
    let kind = constraint.get("kind").and_then(Value::as_str);
    if matches!(kind, Some("json_object" | "json_schema"))
        || (!request.tools.is_empty() && request.tool_choice.as_str() == Some("auto"))
    {
        request.stop.clone()
    } else {
        vec![]
    }
}

fn tool_request(request: &Request) -> ToolRequest {
    ToolRequest {
        tools: request.tools.clone(),
        tool_choice: request.tool_choice.clone(),
        parallel_tool_calls: request.parallel_tool_calls,
        constraint: requested(request).is_some(),
    }
}

/// A call grammar keeps the form of the template, and so does a strict tool without one.
fn call_forms(request: &Request) -> CallForms {
    if requested(request).is_some() {
        return CallForms::Template;
    }
    let strict = |tool: &&Value| matches!(tool.get("function").and_then(|f| f.get("strict")), Some(Value::Bool(true)));
    let name = |tool: &Value| tool.get("function")?.get("name")?.as_str().map(str::to_owned);
    CallForms::Any { strict: request.tools.iter().filter(strict).filter_map(name).collect() }
}

/// Whether a NemoChonk generation prompt prefilled `[THINK][/THINK]` (thinking off). `append_empty_think` adds the
/// pair only after `[/INST]` or `[/TOOL_RESULTS]`, so the actual prompt IDs decide, not the request flag alone.
fn prefilled_empty_think(nemochonk: bool, enable_thinking: bool, prompt_ids: &[i64]) -> bool {
    nemochonk
        && !enable_thinking
        && prompt_ids.ends_with(&[
            i64::from(crucible_chat::nemochonk::THINK),
            i64::from(crucible_chat::nemochonk::END_THINK),
        ])
}

impl CompletionResponse {
    pub fn new(
        service: &Service,
        request: &Request,
        prompt_ids: &[i64],
        sink: Option<Box<dyn Sink>>,
    ) -> Res<CompletionResponse> {
        let mut output = CompletionResponse::before_submit(service, request, prompt_ids, sink)?;
        output.start_text(service)?;
        Ok(output)
    }

    /// An output without a job: it can send headers and keepalives. start_text comes before its first token.
    pub fn before_submit(
        service: &Service,
        request: &Request,
        prompt_ids: &[i64],
        sink: Option<Box<dyn Sink>>,
    ) -> Res<CompletionResponse> {
        let chat = request.kind == "chat";
        let mut base = Dict::new();
        base.insert("id".into(), Value::Str(format!("{}{}", if chat { "chatcmpl-" } else { "cmpl-" }, uuid4_hex())));
        base.insert("object".into(), Value::str(if chat { "chat.completion.chunk" } else { "text_completion" }));
        base.insert("created".into(), Value::Int(wall_time() as i64));
        base.insert("model".into(), Value::Str(request.model.clone()));
        base.insert("seed".into(), crate::pyval::IntoValue::into_value(request.seed));
        let stop = stop_strings(request);
        let stream_calls = request.stream && service.opt.stream_tool_calls;
        let glm5next = service.tokenizer.flag("glm5next");
        let deepseekv41 = service.tokenizer.flag("deepseekv41");
        let (flavor, think_end) = family_parsers_for(
            service.tokenizer.flag("hy4"),
            service.tokenizer.flag("qwen4"),
            glm5next,
            deepseekv41,
        );
        let whole = service.opt.extend_tool_tails;
        let tools = if chat && !request.tools.is_empty() {
            Some(ToolOutput::new(flavor, tool_request(request), stream_calls, whole).map_err(tool_fail)?)
        } else {
            None
        };
        let deepseek_dsml_id =
            if flavor == Flavor::DeepseekV41 && tools.is_some() { service.tokenizer.deepseek_dsml_id() } else { None };
        let end_id = match service.tokenizer.think_end_id() {
            Value::Int(i) if i >= 0 => Some(i as u32),
            _ => None,
        };
        let inkling = (chat && service.tokenizer.flag("inkling2"))
            .then(|| crucible_chat::inkling2::Inkling2StreamParser::new().with_ignore_eos(request.ignore_eos))
            .map(|parser| Box::new(parser.with_forms(call_forms(request))));
        let muse_glimmer = (chat && service.tokenizer.flag("muse_glimmer")).then(|| {
            let parser = crucible_chat::muse_glimmer::MuseGlimmerStreamParser::new().with_ignore_eos(request.ignore_eos);
            Box::new(match &tools {
                Some(output) => parser.with_definitions(output.definitions.clone()),
                None => parser,
            })
        });
        let nemochonk = (chat && service.tokenizer.flag("nemochonk"))
            .then(|| crucible_chat::nemochonk::Parser::with_tools(request.offers_tools()))
            .map(|parser| Box::new(parser.with_ignore_eos(request.ignore_eos).with_forms(call_forms(request))));
        let mut think = ThinkSplitter::new(opens_thinking(request, glm5next), think_end, end_id);
        if flavor == Flavor::DeepseekV41 {
            think.keep_reasoning_prefix();
        }
        if inkling.is_some() || muse_glimmer.is_some() || nemochonk.is_some() {
            // The model generates its own opening marker. Do not start in the Qwen reasoning channel.
            think.thinking = false;
        }
        if nemochonk.is_some() {
            think.enabled = false;
        }
        // append_empty_think prefills [THINK][/THINK] only when the prompt ends with [/INST] or [/TOOL_RESULTS],
        // so read the actual prompt IDs rather than the request flag alone.
        let thinking_off_prefill = prefilled_empty_think(nemochonk.is_some(), request.enable_thinking, prompt_ids);
        Ok(CompletionResponse {
            request: request.clone(),
            prompt_count: prompt_ids.len() as i64,
            base,
            text_frame: String::new(),
            stream: StreamState::Value(Value::Null),
            ids: vec![],
            text: String::new(),
            raw_text: String::new(),
            displayed: 0,
            scores: None,
            stop_filter: StopSequences::new(&stop),
            tools,
            think,
            deepseek_dsml_id,
            inkling,
            muse_glimmer,
            nemochonk,
            thinking_off_prefill,
            native_invalid: None,
            native_sites: vec![],
            reasoning_sites: vec![],
            held_prose: vec![String::new()],
            held_stop: StopSequences::new(&stop),
            held_run: 0,
            reasoning_tokens: 0,
            closed: None,
            end_of_turn_kept: [0, 0],
            end_of_turn_at: None,
            reasoning_calls: None,
            token_time: Value::Null,
            headers_sent: false,
            adapted: None,
            message: None,
            sink,
            flavor,
            stream_tool_calls: stream_calls,
            whole,
            retry: retry::allowed(service, request),
            answered: false,
            answer_from: 0,
            muted: false,
            retried: None,
            place: None,
            upstream_truncated: false,
            capture_finish: 0,
            call_parts: 0,
            looped: false,
        })
    }

    fn streamed_tool_fallback(&self) -> bool {
        self.tools.as_ref().is_some_and(|t| t.fallback && t.streamed_calls_started())
    }

    fn view(&self) -> OutView {
        OutView {
            prompt_count: self.prompt_count,
            matched: if self.stop_filter.stopped { self.stop_filter.matched.clone() } else { None },
            call_sites: vec![],
            reasoning_sites: vec![],
            reasoning: None,
            max_tokens_truncated: Some(self.upstream_truncated),
            streamed_tool_fallback: self.streamed_tool_fallback(),
        }
    }

    /// The handler's sse() or the sink's.
    fn sse(&mut self, wire: &mut Wire, body: Value) -> Res<()> {
        if let Some(mut sink) = self.sink.take() {
            let view = self.view();
            let result = match &body {
                Value::Str(s) if s == "[DONE]" => sink.done(wire, &view),
                Value::Dict(d) => sink.chunk(wire, d, &view),
                _ => Ok(()),
            };
            self.sink = Some(sink);
            return result;
        }
        wire.sse(&body)
    }

    fn call_sites(&self) -> &[usize] {
        if self.native_sites.is_empty() {
            self.tools.as_ref().map_or(&[], ToolOutput::call_sites)
        } else {
            &self.native_sites
        }
    }

    fn send_json(&mut self, wire: &mut Wire, body: Value, queue_wait_ms: Option<u64>) -> Res<()> {
        let reply = if let Some(mut sink) = self.sink.take() {
            let mut view = self.view();
            view.call_sites = self.call_sites().to_vec();
            view.reasoning_sites = std::mem::take(&mut self.reasoning_sites);
            view.reasoning = self.think.enabled.then(|| self.think.reasoning.clone());
            let reply = sink.reply(&body, &view);
            self.sink = Some(sink);
            reply
        } else {
            body
        };
        let mut headers: Vec<(String, String)> = Vec::new();
        if let Some(value) = self.adapted.take() {
            headers.push((ADAPTED_HEADER.into(), value));
        }
        if let Some(ms) = queue_wait_ms {
            headers.push((crate::wire::QUEUE_WAIT_HEADER.into(), ms.to_string()));
        }
        wire.send_json(200, &reply, &headers)
    }

    /// Send the stream's HTTP 200 headers (at admission).
    pub fn start_text(&mut self, service: &Service) -> Res<()> {
        self.stream = service.tokenizer.stream()?;
        Ok(())
    }

    pub fn headers(&mut self, wire: &mut Wire) -> Res<()> {
        if !self.request.stream || self.headers_sent {
            return Ok(());
        }
        if self.is_choice() {
            self.headers_sent = true; // The reply sends them with its first frame.
            return Ok(());
        }
        wire.send_response(200);
        wire.send_header("Content-Type", "text/event-stream");
        if let Some(names) = &self.adapted {
            wire.send_header(ADAPTED_HEADER, names);
        }
        wire.send_header("Cache-Control", "no-cache");
        wire.send_header("Connection", "close");
        wire.end_headers()?;
        self.headers_sent = true;
        Ok(())
    }

    fn configure_tool_stream(&mut self) {
        let Some(stream) = self.tools.as_mut().and_then(|tools| tools.stream.as_mut()) else { return };
        if let Some(names) = self.sink.as_mut().and_then(|sink| sink.delegate_input_buffering()) {
            stream.buffer_tools(names);
        }
    }

    pub fn start(&mut self, wire: &mut Wire) -> Res<()> {
        if !self.request.stream {
            return Ok(());
        }
        self.headers(wire)?;
        self.configure_tool_stream();
        if self.request.kind == "chat" {
            self.chunk(wire, Value::Dict(dict! {"role" => "assistant", "content" => ""}), None, None, None, false)?;
        }
        Ok(())
    }

    pub fn chunk(
        &mut self,
        wire: &mut Wire,
        delta: Value,
        reason: Option<&str>,
        token: Option<i64>,
        extra: Option<&Dict>,
        ended: bool,
    ) -> Res<()> {
        if self.muted {
            return Ok(());
        }
        let mut choice =
            dict! {"index" => self.index(), "finish_reason" => reason.map(Value::str).unwrap_or(Value::Null)};
        if ended {
            choice.insert("stop_reason".into(), self.stop_reason());
        }
        choice.insert(if self.request.kind == "chat" { "delta" } else { "text" }.into(), delta);
        if let Some(t) = token {
            if self.request.return_token_ids {
                choice.insert("token_id".into(), Value::Int(t));
            }
        }
        if ended {
            choice.extend(self.own_fields());
        }
        let mut body = self.base.clone();
        body.insert("choices".into(), Value::List(vec![Value::Dict(choice)]));
        if self.request.include_usage {
            body.insert("usage".into(), Value::Null);
        }
        if self.request.crucible_metrics && token.is_some() {
            body.insert("crucible_t".into(), self.token_time.clone());
        }
        if let Some(extra) = extra {
            for (k, v) in extra {
                body.insert(k.clone(), v.clone());
            }
        }
        self.sse(wire, Value::Dict(body))
    }

    /// Text deltas repeat the same envelope for the whole stream. Preserve the generic
    /// chunk path for typed sinks, metrics, and non-text events.
    fn text_chunk(&mut self, wire: &mut Wire, text: &str, token: Option<i64>, reasoning: bool) -> Res<()> {
        use std::fmt::Write;
        let chat = self.request.kind == "chat";
        if self.sink.is_some() || self.request.crucible_metrics || (reasoning && !chat) {
            let delta = if chat || reasoning {
                let key = if reasoning { "reasoning_content" } else { "content" };
                Value::Dict(dict! {key => text})
            } else {
                Value::str(text)
            };
            return self.chunk(wire, delta, None, token, None, false);
        }
        let index = self.index();
        let frame = &mut self.text_frame;
        if frame.is_empty() {
            let base = crate::pyval::dumps_reply(&Value::Dict(self.base.clone()))?;
            frame.reserve(base.len() + 160);
            frame.push_str("data: ");
            frame.push_str(base.strip_suffix('}').expect("object"));
            write!(frame, r#", "choices": [{{"index": {index}, "finish_reason": null, "#).expect("string write");
        }
        let prefix = frame.len();
        frame.push_str(match (chat, reasoning) {
            (false, _) => r#""text": "#,
            (true, false) => r#""delta": {"content": "#,
            (true, true) => r#""delta": {"reasoning_content": "#,
        });
        crucible_chat::pyjson::write_string(frame, text, true);
        if chat {
            frame.push('}');
        }
        if let Some(id) = token.filter(|_| self.request.return_token_ids) {
            write!(frame, r#", "token_id": {id}"#).expect("string write");
        }
        frame.push_str("}]");
        if self.request.include_usage {
            frame.push_str(r#", "usage": null"#);
        }
        frame.push_str("}\n\n");
        let sent = wire.write_sse(frame.as_bytes());
        frame.truncate(prefix);
        sent
    }

    pub fn content(&mut self, wire: &mut Wire, text: &str, token: Option<i64>) -> Res<()> {
        self.answered |= !text.is_empty() && (self.nemochonk.is_none() || !text.trim().is_empty());
        self.call_parts += usize::from(!text.is_empty());
        if !self.muted
            && self.request.stream && (!text.is_empty() || (token.is_some() && self.request.return_token_ids)) {
            self.text_chunk(wire, text, token, false)?;
            self.displayed += py_len(text);
        }
        Ok(())
    }

    /// Text of the content (it starts at the byte offset base) and call deltas, in the order in which the model wrote
    /// them. The deltas of an output that keeps no order follow the text.
    fn content_and_calls(
        &mut self,
        wire: &mut Wire,
        text: &str,
        base: usize,
        deltas: Vec<Value>,
        mut token: Option<i64>,
    ) -> Res<()> {
        let mut from = 0;
        self.answered |= !deltas.is_empty();
        self.call_parts += deltas.len();
        for delta in deltas {
            let call = delta.get("tool_calls").and_then(Value::as_list).and_then(|calls| calls.first());
            let index = match call.and_then(|call| call.get("index")) {
                Some(Value::Int(index)) => usize::try_from(*index).ok(),
                _ => None,
            };
            let site = index.and_then(|i| self.call_sites().get(i).copied());
            let at = site.map_or(text.len(), |site| site.saturating_sub(base).clamp(from, text.len()));
            self.content(wire, &text[from..at], token.take())?;
            self.chunk(wire, delta, None, None, None, false)?;
            from = at;
        }
        self.content(wire, &text[from..], token)
    }

    pub fn reasoning(&mut self, wire: &mut Wire, text: &str, token: Option<i64>) -> Res<()> {
        if !self.muted
            && self.request.stream && (!text.is_empty() || (token.is_some() && self.request.return_token_ids)) {
            self.text_chunk(wire, text, token, true)?;
        }
        Ok(())
    }

    pub fn stop_reason(&self) -> Value {
        if self.stop_filter.stopped {
            self.stop_filter.matched.clone().map(Value::Str).unwrap_or(Value::Null)
        } else {
            Value::Null
        }
    }

    pub fn token(&mut self, wire: &mut Wire, service: &Service, token: i64, server_time: Value) -> Res<()> {
        let (thinking, raw) = (self.thinking(), self.raw_text.len());
        self.read_token(wire, service, token, server_time)?;
        self.mark_answer(token, thinking, raw);
        self.mark_call_end(raw);
        Ok(())
    }

    fn read_token(&mut self, wire: &mut Wire, service: &Service, token: i64, server_time: Value) -> Res<()> {
        self.ids.push(token);
        self.token_time = server_time;
        let raw_delta = service.tokenizer.step(&self.stream, token)?;
        self.raw_text.push_str(&raw_delta);
        if let Some(parser) = &mut self.nemochonk {
            let id = u32::try_from(token).map_err(|_| ApiError::status("Invalid token ID.", 502))?;
            let delta = parser.feed(id, &raw_delta);
            // A multibyte code point can span several ordinary IDs, even when step returns no text.
            if delta.reasoning_tokens > 0 || !delta.reasoning.is_empty() {
                self.think.enabled = true; // also for an ID without text: usage counts it
                self.add_native_reasoning(&delta.reasoning, self.text.len());
                self.reasoning_tokens += delta.reasoning_tokens;
                return self.reasoning(wire, &delta.reasoning, Some(token));
            }
            let text = self.stop_filter.feed(&delta.content);
            self.text.push_str(&text);
            return self.content(wire, &text, Some(token));
        }
        if self.inkling.is_some() {
            return self.inkling_token(wire, token, &raw_delta);
        }
        if self.muse_glimmer.is_some() {
            return self.muse_glimmer_token(wire, token, &raw_delta);
        }
        let thinking = self.think.thinking;
        let id = u32::try_from(token).ok();
        let (reasoning, answer) = match (self.deepseek_dsml_id, self.tools.as_mut()) {
            (Some(dsml), Some(tools)) => tools.deepseek_token(&mut self.think, &raw_delta, id, dsml, false),
            _ => self.think.feed(&raw_delta, id),
        };
        let mut token = Some(token);
        if thinking {
            self.reasoning_tokens += 1;
            self.reasoning(wire, &reasoning, token)?;
            token = None;
        }
        if self.deepseek_dsml_id.is_some() && self.think.thinking {
            // The DSML parser still holds a possible boundary in the reasoning stream.
            return Ok(());
        }
        let delta = self.stop_filter.feed_owned(answer);
        self.text.push_str(&delta);
        let Some(tools) = self.tools.as_mut() else { return self.content(wire, &delta, token) };
        let base = tools.content_len();
        let mut shown = tools.feed(&delta).map_err(tool_fail)?;
        let deltas = tools.take_deltas();
        // One token can complete a valid call or an example and fail the call after it. The first part then goes out.
        if self.retry && !self.answered && tools.invalid.is_some() && deltas.is_empty() && tools.failed_first() {
            return Ok(());
        }
        // A sink keeps the order of the items. When calls wait for the end, the text after the first one waits too.
        let waits = self.sink.is_some() && self.request.stream && !self.stream_tool_calls;
        if let Some(&site) = tools.call_sites().first().filter(|_| waits) {
            // The loop guard and the retry rule count this text in the JSON reply, so they count it here too.
            let held = shown.len() > site.saturating_sub(base);
            self.answered |= held;
            self.call_parts += usize::from(held);
            shown.truncate(site.saturating_sub(base));
        }
        self.content_and_calls(wire, &shown, base, deltas, token)
    }

    /// The reasoning parser: a new tool parser of the same class on the reasoning text. The grammar did not apply to
    /// this text, so the parser takes only calls that the grammar could have made.
    fn reasoning_parser(&self, text: &str) -> Res<ToolOutput> {
        let mut request = tool_request(&self.request);
        request.constraint = false;
        let parser = ToolOutput::new(self.flavor, request, false, self.whole).map_err(tool_fail)?;
        let mut parser = parser.for_reasoning(requested(&self.request).is_some());
        parser.feed(text).map_err(tool_fail)?;
        Ok(parser)
    }

    /// CompletionResponse.calls_from_reasoning
    pub fn calls_from_reasoning(&mut self) -> Res<bool> {
        let Some(tools) =
            self.tools.as_ref().filter(|_| self.inkling.is_none() && self.muse_glimmer.is_none() && self.nemochonk.is_none())
        else {
            return Ok(false);
        };
        if self.deepseek_dsml_id.is_some() {
            // Ordinary tokens can spell DSML in closed reasoning. Only a valid block that ends an open one is a call.
            if self.think.thinking {
                self.reasoning_calls =
                    tools.deepseek_block_in_reasoning(&self.think.reasoning).map_err(tool_fail)?;
            }
            return Ok(self.reasoning_calls.is_some());
        }
        let text = if self.think.thinking {
            format!("{}{}", self.think.reasoning, self.think.pending())
        } else if self.think.enabled && crucible_chat::pystr::strip(&self.think.answer).is_empty() {
            self.think.reasoning.clone()
        } else {
            return Ok(false);
        };
        let parsed = self.reasoning_parser(&text).and_then(|mut p| {
            let calls = p.checked_calls().map_err(tool_fail)?;
            // Text after a call means that the model quotes the call.
            Ok(if p.only_calls_at_the_end() { calls } else { vec![] })
        });
        let calls = match parsed {
            Ok(calls) => calls,
            Err(Fail::Api(e)) if e.status == 502 => return Ok(false),
            Err(e) => return Err(e),
        };
        if !calls.is_empty() {
            self.reasoning_calls = Some(text);
        }
        Ok(!calls.is_empty())
    }

    pub fn open_call(&self) -> Res<bool> {
        match &self.tools {
            Some(t) => t.open_call().map_err(tool_fail),
            None => Ok(false),
        }
    }

    /// Add thought text that a native parser released after `at` bytes of answer text. The stream opens an item for it
    /// only when it has text. Two consecutive reasoning deltas form one item, just as in ResponsesSink::current.
    fn add_native_reasoning(&mut self, reasoning: &str, at: usize) {
        if reasoning.is_empty() {
            return;
        }
        if !self.request.stream && at != 0 && self.reasoning_sites.last().is_none_or(|&(previous, _)| previous != at) {
            self.reasoning_sites.push((at, self.think.reasoning.len()));
        }
        self.think.enabled = true;
        self.think.reasoning.push_str(reasoning);
    }

    pub(crate) fn continues_thought(&self, token: i64) -> bool {
        self.thinking()
            && !self
                .nemochonk
                .as_ref()
                .is_some_and(|parser| u32::try_from(token).is_ok_and(|id| parser.restarts_thought(id)))
    }

    /// The output is inside an open thought that the server can close.
    pub(crate) fn thinking(&self) -> bool {
        self.think.thinking || self.nemochonk.as_ref().is_some_and(|parser| parser.reasoning())
    }

    /// A stop string is in the text that went out, or in held text that will go out.
    pub(crate) fn stopped(&self) -> bool {
        self.stop_filter.stopped || self.held_stop.stopped
    }

    /// The calls and deltas of a native group, and the held text for the content. A failed group is text, as in
    /// ToolOutput::finish.
    /// Native JSON calls are atomic. Never emit a partial group, even when its first call is valid.
    fn check_native(&mut self, native: NativeCalls, upstream: &str) -> Res<(Vec<Value>, Vec<Value>, Vec<String>)> {
        if self.stop_filter.stopped {
            return Ok(Default::default());
        }
        let checked = if upstream == "length" && !native.eos_seen {
            if native.held.is_empty() {
                return Ok((vec![], vec![], native.plain));
            }
            Err("incomplete_call")
        } else {
            match (native.calls, self.tools.as_mut()) {
                (Err(code), _) => Err(code),
                (Ok(calls), Some(tools)) => match tools.checked_json_calls(calls) {
                    Ok(checked) => Ok(checked),
                    Err(ToolError::Malformed { code, .. }) => Err(code),
                    Err(error) => return Err(tool_fail(error)),
                },
                (Ok(calls), None) if calls.is_empty() => Ok((calls, vec![])),
                (Ok(_), None) => Err("unknown_function"),
            }
        };
        match checked {
            Ok((calls, deltas)) => Ok((calls, deltas, native.plain)),
            Err(code) => {
                self.native_invalid = Some(code);
                Ok((vec![], vec![], vec![native.held]))
            }
        }
    }

    pub fn finish(&mut self, wire: &mut Wire, service: &Service, event: &Dict) -> Res<()> {
        let end = self.conclude(service, event)?;
        self.deliver(wire, service, event, end)
    }

    fn separate_native_call(&mut self, tail: &mut String) {
        // No stop can span a call. Count the released prefix before placing the call, even for multibyte text.
        tail.push_str(&self.stop_filter.flush());
        if self.nemochonk.is_some() {
            self.native_sites.push(self.text.len() + tail.len());
        }
    }

    /// Parse the complete output. Nothing goes to the client yet.
    pub(crate) fn conclude(&mut self, service: &Service, event: &Dict) -> Res<Conclusion> {
        let decoded = service.tokenizer.decode(&self.ids)?;
        if !decoded.starts_with(&self.raw_text) {
            return Err(ApiError::status("The incremental tokenizer output is inconsistent.", 500).into());
        }
        let rest = decoded[self.raw_text.len()..].to_string();
        let mut upstream = event.get("finish_reason").and_then(Value::as_str).unwrap_or("");
        let (reasoning_tail, answer, mut native) = if let Some(parser) = &mut self.nemochonk {
            let delta = parser.text(&rest);
            let (reasoning, answer) = (delta.reasoning.into_owned(), delta.content.into_owned());
            let eos_seen = parser.stopped();
            let calls = parser.finish();
            let held = parser.take_held();
            // Without calls, the held text is an answer that started inside the reasoning.
            let no_calls = calls.as_ref().is_ok_and(Vec::is_empty);
            let (held, plain) = if no_calls {
                (String::new(), vec![held])
            } else {
                (held, std::iter::once(String::new()).chain(parser.take_prose()).collect())
            };
            // The parser gives the prose after a call at the end. A stop string in it came before the token limit.
            if calls.is_ok() && !no_calls {
                for run in &plain {
                    self.held_stop.feed(run);
                    self.held_stop.flush();
                }
                if self.held_stop.stopped {
                    upstream = "stop";
                }
            }
            // Decode flushes a cut UTF-8 scalar at the limit. It can be the only text of the last thought.
            self.add_native_reasoning(&reasoning, self.text.len());
            (reasoning, answer, Some(NativeCalls { calls, held, plain, eos_seen }))
        } else if self.inkling.is_some() {
            let at = self.text.len();
            let (reasoning, _) = self.inkling_feed(None, &rest);
            if self.stopped() {
                // The stop string came before the token limit.
                upstream = "stop";
            }
            let parser = self.inkling.as_mut().expect("Inkling response");
            let (tail, answer, mut native) = inkling::finish(parser, upstream);
            // At the output end, the parser releases a partial tag as text. A stop string can be in it.
            let last = native.plain.concat();
            self.held_stop.feed(&last);
            if self.stopped() {
                upstream = "stop";
            } else if upstream == "length" && (self.request.ignore_eos || !native.eos_seen) && !self.looped {
                // Text can follow a call, so a group that the token limit cuts is not the end of the content. It stays
                // out. The end of a looped call is known: nothing follows it.
                native.held.clear();
            }
            native.plain = std::mem::take(&mut self.held_prose);
            native.plain.last_mut().expect("one run or more").push_str(&last);
            self.add_native_reasoning(&tail, at);
            (reasoning + &tail, answer, Some(native))
        } else if self.muse_glimmer.is_some() {
            let at = self.text.len();
            let (reasoning, _) = self.muse_glimmer_feed(None, &rest);
            if self.stopped() {
                upstream = "stop";
            }
            let parser = self.muse_glimmer.as_mut().expect("Muse-Glimmer response");
            let (tail, answer, mut native) = muse_glimmer::finish(parser, upstream);
            let last = native.plain.concat();
            self.held_stop.feed(&last);
            if self.stopped() {
                upstream = "stop";
            } else if upstream == "length" && (self.request.ignore_eos || !native.eos_seen) && !self.looped {
                native.held.clear();
            }
            native.plain = std::mem::take(&mut self.held_prose);
            native.plain.last_mut().expect("one run or more").push_str(&last);
            self.add_native_reasoning(&tail, at);
            (reasoning + &tail, answer, Some(native))
        } else if let (Some(dsml), Some(tools)) = (self.deepseek_dsml_id, self.tools.as_mut()) {
            let (reasoning, answer) = tools.deepseek_token(&mut self.think, &rest, None, dsml, true);
            (reasoning, answer, None)
        } else {
            let (reasoning, answer) = self.think.feed(&rest, None);
            let (held, _) = self.think.flush();
            (reasoning + &held, answer, None)
        };
        let mut tail = self.stop_filter.feed(&answer);
        if let Some(n) = native.as_mut().filter(|_| self.request.ignore_eos) {
            n.eos_seen = false;
        }
        let eos_seen = native.as_ref().is_some_and(|n| n.eos_seen);
        let native_cut = upstream == "length" && native.is_some() && !eos_seen;
        let native_held = native.as_ref().map_or(0, |n| n.held.len());
        let native = match native {
            Some(native) => {
                let (mut calls, mut deltas, runs) = self.check_native(native, upstream)?;
                // A stop string applies to this text too. The tag parsers get their text after the filter.
                for (index, run) in runs.iter().enumerate() {
                    if index > 0 {
                        self.separate_native_call(&mut tail);
                    }
                    tail.push_str(&self.stop_filter.feed(run));
                }
                if self.stop_filter.stopped {
                    calls.clear();
                    deltas.clear();
                }
                Some((calls, deltas))
            }
            None => None,
        };
        tail.push_str(&self.stop_filter.flush());
        let full_text = format!("{}{}", self.text, tail);
        let mut reason = if self.stop_filter.stopped { "stop" } else { upstream }.to_string();
        self.upstream_truncated = reason == "length" && !(native.is_some() && eos_seen);
        let mut deltas = vec![];
        let mut message;
        if let Some((calls, native_deltas)) = native {
            let mut body = dict! {"role" => "assistant", "content" => full_text.as_str()};
            if !calls.is_empty() {
                if full_text.is_empty() {
                    body.insert("content".into(), Value::Null);
                }
                body.insert("tool_calls".into(), Value::List(calls));
                reason = "tool_calls".into();
            } else if eos_seen && reason == "length" {
                // An explicit end marker on the last allowed token is not a truncation.
                reason = "stop".into();
            }
            message = Value::Dict(body);
            deltas = native_deltas;
        } else if let Some(text) = self.reasoning_calls.clone() {
            let mut parser = self.reasoning_parser(&text)?;
            (message, deltas, reason) = parser.finish(&reason).map_err(tool_fail)?;
            self.tools = Some(parser);
            if let Value::Dict(d) = &mut message {
                d.insert("content".into(), Value::Null);
            }
        } else if let Some(tools) = self.tools.as_mut() {
            tools.feed_tail(&tail).map_err(tool_fail)?;
            tools.stopped = self.stop_filter.stopped;
            (message, deltas, reason) = tools.finish(&reason).map_err(tool_fail)?;
        } else {
            message = Value::Dict(dict! {"role" => "assistant", "content" => full_text.clone()});
        }
        if self.think.enabled {
            if let Value::Dict(d) = &mut message {
                let reasoning = if self.preserves_reasoning_whitespace() {
                    self.think.reasoning.as_str()
                } else {
                    crucible_chat::pystr::strip(&self.think.reasoning)
                };
                d.insert("reasoning_content".into(), Value::str(reasoning));
            }
        }
        self.name_loop(&mut reason);
        let native_failed = self.native_invalid.map(|_| native_held);
        Ok(Conclusion { message, deltas, reason, reasoning_tail, full_text, native_cut, native_failed })
    }

    pub(crate) fn deliver(&mut self, wire: &mut Wire, service: &Service, event: &Dict, end: Conclusion) -> Res<()> {
        let Conclusion { message, deltas, reason, reasoning_tail, full_text, native_cut, .. } = end;
        self.message = Some(message.clone());
        // A bypass leaves no state that a later prompt can match.
        let reusable = self.request.kind == "chat" && self.request.cache_control != "bypass";
        if reusable && service.tokenizer.has("remember_output") {
            service.tokenizer.remember_output(&self.ids, &message, self.thinking_off_prefill)?;
        }
        let n = self.ids.len() as i64;
        let mut usage = dict! {"prompt_tokens" => self.prompt_count, "completion_tokens" => n, "total_tokens" => self.prompt_count + n};
        let mut details: Option<Dict> = None;
        // The server can close a native thought before it has text.
        if self.think.enabled || self.closed.is_some() {
            let mut d = dict! {"reasoning_tokens" => self.reasoning_tokens};
            if let Some(c) = &self.closed {
                d.insert("reasoning_closed_at".into(), Value::Int(c.tokens));
                d.insert("reasoning_closed_by".into(), Value::str(c.by));
            }
            details = Some(d);
        } else if let Some(by) = &self.request.thinking_skipped_by {
            details = Some(dict! {"reasoning_skipped_by" => by});
        }
        if self.reasoning_calls.is_some() {
            let calls = message.get("tool_calls").and_then(|c| c.as_list()).map(|c| c.len()).unwrap_or(0);
            // Python: usage["completion_tokens_details"] |= ... raises KeyError when the dict is missing.
            let Some(d) = details.as_mut() else {
                return Err(Fail::unexpected("KeyError", "response.py:finish"));
            };
            d.insert("tool_call_from_reasoning".into(), Value::Int(calls as i64));
        }
        if let Some(d) = details.take() {
            usage.insert("completion_tokens_details".into(), Value::Dict(d));
        }
        let kept: i64 = self.end_of_turn_kept.iter().sum();
        if kept != 0 {
            let mut d = usage.get("completion_tokens_details").and_then(|v| v.as_dict().cloned()).unwrap_or_default();
            d.insert("end_of_turn_kept".into(), Value::Int(kept));
            usage.insert("completion_tokens_details".into(), Value::Dict(d));
        }
        if let Some(discarded) = self.retried {
            let mut d = usage.get("completion_tokens_details").and_then(|v| v.as_dict().cloned()).unwrap_or_default();
            d.insert("tool_call_retried".into(), Value::Bool(true));
            d.insert("tool_call_discarded_tokens".into(), Value::Int(discarded));
            usage.insert("completion_tokens_details".into(), Value::Dict(d));
        }
        if let Some(cached) = event.get("cached_tokens") {
            let Value::Int(c) = cached else {
                return Err(ApiError::status("The engine returned an invalid cache count.", 500).into());
            };
            if !(0..=self.prompt_count).contains(c) {
                return Err(ApiError::status("The engine returned an invalid cache count.", 500).into());
            }
            usage.insert("prompt_tokens_details".into(), Value::Dict(dict! {"cached_tokens" => *c}));
        }
        if self.request.crucible_metrics {
            usage.insert("crucible_metrics".into(), event.get("crucible_metrics").cloned().unwrap_or(Value::Null));
        }
        let request_id = wire.request_id();
        let tools = self.tools.as_ref();
        let fallback = self.native_invalid.is_some() || tools.is_some_and(|t| t.fallback);
        if fallback {
            let invalid = self.native_invalid.or(tools.and_then(|t| t.invalid.as_deref()));
            usage.insert("tool_call_fallback".into(), Value::Bool(true));
            usage.insert("tool_call_invalid".into(), invalid.map(Value::str).unwrap_or(Value::Null));
            // The token limit, the loop guard or a client stop string cuts a legal prefix. That is not a fault of the
            // grammar.
            let violation = crate::structured::violation(&self.request)
                && !native_cut
                && !self.looped
                && !self.stop_filter.stopped
                && !tools.is_some_and(|t| t.free_text);
            service.emit(&crate::metrics::fallback_line(
                &request_id,
                n,
                self.request.stream,
                invalid,
                wire.client_request_id.as_deref(),
                violation,
            ));
        } else if let Some(tools) = self.tools.as_ref() {
            let calls = message.get("tool_calls").and_then(|c| c.as_list()).map(|c| c.len()).unwrap_or(0);
            if !tools.unchecked.is_empty() && calls > 0 {
                service.emit(&crate::metrics::tool_pass_line(
                    &request_id,
                    self.request.stream,
                    calls,
                    &tools.unchecked,
                ));
            }
        }
        let cached = event.get("cached_tokens").cloned();
        if let Some(session_key) = wire.jobs.last().and_then(|j| j.session_key()) {
            service.backend.record_finish_outcome(session_key, &reason);
        }
        // Capture the client-visible result after stop filtering, tool parsing and retries.
        self.capture_finish = match reason.as_str() {
            "stop" => 1,
            "length" => 2,
            "tool_calls" => 3,
            "content_filter" => 4,
            _ => 0,
        };
        let draft = crate::timings::draft_counters(&wire.jobs, event, n);
        let timing = crate::timings::timings(&wire.jobs, self.prompt_count, n, cached.as_ref(), None, draft.as_ref());
        let mut timing = timing.map(|t| dict! {"timings" => Value::Dict(t)});
        if let Some(place) = &mut self.place {
            place.timings = timing.take();
        }
        if self.request.stream {
            self.reasoning(wire, &reasoning_tail, None)?;
            self.finish_stream(wire, &message, deltas, &reason, usage, timing)
        } else {
            let mut choice =
                dict! {"index" => self.index(), "finish_reason" => reason.as_str(), "stop_reason" => self.stop_reason()};
            if self.request.kind == "chat" {
                choice.insert("message".into(), message);
            } else {
                choice.insert("text".into(), Value::Str(full_text));
            }
            if self.request.return_token_ids {
                choice.insert("token_ids".into(), ints(&self.ids));
            }
            if self.request.top_logprobs != 0 {
                let scores = self.scores.clone().unwrap_or(Value::Null);
                let first =
                    self.ids.first().copied().ok_or_else(|| Fail::unexpected("IndexError", "response.py:finish"))?;
                choice.insert("logprobs".into(), scoring_field(&self.request, first, &scores)?);
            }
            choice.extend(self.own_fields());
            let queue_wait = match wire.first_turn() {
                Value::Dict(turn) => crate::handler::queue_wait::queue_wait_ms(&turn, event),
                _ => None,
            };
            if let Some(place) = &mut self.place {
                place.end = Some(ChoiceEnd { choice: Value::Dict(choice), usage, queue_wait_ms: queue_wait });
                return Ok(());
            }
            let mut body = self.base.clone();
            body.insert("object".into(), Value::str(self.whole_object()));
            body.insert("choices".into(), Value::List(vec![Value::Dict(choice)]));
            body.insert("usage".into(), Value::Dict(usage));
            if let Some(t) = timing {
                body.extend(t);
            }
            self.send_json(wire, Value::Dict(body), queue_wait)
        }
    }

    /// Families whose chat templates replay `reasoning_content` verbatim must keep leading/trailing whitespace.
    fn preserves_reasoning_whitespace(&self) -> bool {
        self.flavor == Flavor::DeepseekV41
            || self.nemochonk.is_some()
            || self.inkling.is_some()
            || self.muse_glimmer.is_some()
    }

    /// The object name of a reply without a stream.
    fn whole_object(&self) -> &'static str {
        if self.request.kind == "chat" {
            "chat.completion"
        } else {
            "text_completion"
        }
    }

    fn finish_stream(
        &mut self,
        wire: &mut Wire,
        message: &Value,
        deltas: Vec<Value>,
        reason: &str,
        usage: Dict,
        timing: Option<Dict>,
    ) -> Res<()> {
        let content = if self.streamed_tool_fallback() {
            // Omit already-streamed raw <tool_call> markup from trailing delta.content.
            self.tools.as_ref().map_or("", |t| t.content_prefix()).to_string()
        } else {
            message.get("content").and_then(Value::as_str).unwrap_or("").to_string()
        };
        let rest = py_slice_from(&content, self.displayed).to_string();
        self.content_and_calls(wire, &rest, content.len() - rest.len(), deltas, None)?;
        let last = if self.request.include_usage { None } else { timing.clone() };
        let empty = if self.request.kind == "chat" { Value::Dict(Dict::new()) } else { Value::str("") };
        self.chunk(wire, empty, Some(reason), None, last.as_ref(), true)?;
        if let Some(place) = &mut self.place {
            place.end = Some(ChoiceEnd { choice: Value::Null, usage, queue_wait_ms: None });
            return Ok(());
        }
        if self.request.include_usage {
            let mut body = self.base.clone();
            body.insert("choices".into(), Value::List(vec![]));
            body.insert("usage".into(), Value::Dict(usage));
            if let Some(t) = timing {
                body.extend(t);
            }
            self.sse(wire, Value::Dict(body))?;
        }
        self.sse(wire, Value::str("[DONE]"))?;
        wire.close_connection = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    //! Mirrors of server/tests/test_hy4_format.py ResponseWiringTests.
    use super::*;
    use crate::conn::Conn;
    use crate::service::StderrLog;
    use crate::traits::{Backend, JobRef, Tokenizer};
    use crucible_chat::pyjson;
    use proptest::prelude::*;
    use std::sync::Arc;

    struct Capture(Vec<u8>);
    impl Conn for Capture {
        fn send_response(&mut self, status: u16) {
            assert_eq!(status, 200);
        }
        fn send_header(&mut self, _: &str, _: &str) {}
        fn end_headers(&mut self) -> Res<()> {
            Ok(())
        }
        fn write(&mut self, data: &[u8]) -> Res<()> {
            self.0.extend_from_slice(data);
            Ok(())
        }
        fn client_gone(&mut self) -> bool {
            false
        }
        fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
            unreachable!()
        }
        fn client_address(&self) -> Option<String> {
            None
        }
        fn log(&self, _: &str) {}
        fn local_port(&self) -> u16 {
            0
        }
        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
            self
        }
    }

    // Step can hold a partial scalar or the entire suffix until decode.
    struct Pieces {
        family: &'static str,
        text: String,
        cuts: [usize; 3],
        remembered: std::sync::atomic::AtomicUsize,
    }
    impl Backend for Pieces {
        fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
            unreachable!()
        }
    }

    impl Tokenizer for Pieces {
        fn has(&self, name: &str) -> bool {
            name == "remember_output"
        }
        fn remember_output(&self, _: &[i64], _: &Value, _: bool) -> Res<()> {
            self.remembered.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
        fn flag(&self, name: &str) -> bool {
            name == self.family
        }
        fn encode(&self, _: &Request) -> Res<Vec<i64>> {
            unreachable!()
        }
        fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
            unreachable!()
        }
        fn render_chat(&self, _: &Request) -> Res<String> {
            unreachable!()
        }
        fn stream(&self) -> Res<StreamState> {
            Ok(Value::Null.into())
        }
        fn step(&self, _: &StreamState, token: i64) -> Res<String> {
            if token == i64::from(crucible_chat::inkling2::EOS_TOKEN_ID) {
                return Ok(String::new());
            }
            let i = token as usize;
            Ok(self.text[self.cuts[i]..self.cuts[i + 1]].into())
        }
        fn decode(&self, _: &[i64]) -> Res<String> {
            Ok(self.text.clone())
        }
    }

    fn frames(request: &Request, family: &'static str, text: &str, offsets: [usize; 2], last_id: i64) -> Vec<Value> {
        replay(request, family, text, offsets, last_id).0
    }

    fn setup(family: &'static str, text: &str, offsets: [usize; 2]) -> (Arc<Pieces>, Service, Wire) {
        let [a, b] = offsets.map(|offset| text.floor_char_boundary(offset % (text.len() + 1)));
        let pieces =
            Arc::new(Pieces { family, text: text.into(), cuts: [0, a.min(b), a.max(b)], remembered: 0.into() });
        let log = Arc::new(StderrLog);
        let service = Service::new(pieces.clone(), pieces.clone(), Default::default(), None, None, log.clone());
        let wire = Wire {
            conn: Box::new(Capture(vec![])),
            response_started: false,
            close_connection: false,
            last_write: 0.0,
            jobs: vec![],
            client_request_id: None,
            log,
            canary: false,
        };
        (pieces, service, wire)
    }

    #[test]
    fn a_pro_worker_can_read_the_thoughts_after_its_reply() {
        let text = "<|message_model|><|content_thinking|>Therefore n = 1.";
        let (_, service, mut wire) = setup("inkling2", text, [text.len(); 2]);
        let sink = Box::new(crate::pro::transport::Capture::default());
        let request = Request::new("chat", "m", 1, 0);
        let mut response = CompletionResponse::new(&service, &request, &[1], Some(sink)).unwrap();
        response.token(&mut wire, &service, 0, Value::Null).unwrap();
        response.finish(&mut wire, &service, &dict! {"finish_reason" => "length"}).unwrap();
        assert_eq!(response.think.reasoning, "Therefore n = 1.");
    }

    /// The frames of the response, and how many replies the tokenizer got to remember.
    fn replay(
        request: &Request,
        family: &'static str,
        text: &str,
        offsets: [usize; 2],
        last_id: i64,
    ) -> (Vec<Value>, usize) {
        let (pieces, service, mut wire) = setup(family, text, offsets);
        let mut response = CompletionResponse::new(&service, request, &[1], None).unwrap();
        response.start(&mut wire).unwrap();
        if !text.is_empty() {
            for id in [0, last_id] {
                response.token(&mut wire, &service, id, Value::Null).unwrap();
            }
        }
        response.finish(&mut wire, &service, &dict! {"finish_reason" => "length"}).unwrap();
        assert!(wire.close_connection);
        let remembered = pieces.remembered.load(std::sync::atomic::Ordering::Relaxed);
        let raw = wire.conn.into_any().downcast::<Capture>().unwrap().0;
        let body = String::from_utf8(raw).unwrap();
        if !request.stream {
            return (vec![pyjson::loads(&body).unwrap()], remembered);
        }
        let data = body.strip_suffix("data: [DONE]\n\n").unwrap().split_terminator("\n\n");
        (data.map(|s| pyjson::loads(s.strip_prefix("data: ").unwrap()).unwrap()).collect(), remembered)
    }

    #[test]
    fn a_bypass_reply_is_not_remembered() {
        for (cache_control, count) in [("auto", 1), ("refresh", 1), ("bypass", 0)] {
            let mut request = Request::new("chat", "m", 16, 0);
            request.cache_control = cache_control.into();
            let text = "<|start|>assistant to=user<|message|>Done.<|eot|>";
            assert_eq!(replay(&request, "muse_glimmer", text, [3, 9], 1).1, count, "{cache_control}");
        }
    }

    proptest! {
        #[test]
        fn inkling_end_marker_beats_length_only_when_complete(
            cut in any::<usize>(),
            end in any::<bool>(),
            stream in any::<bool>(),
        ) {
            let mut request = Request::new("chat", "m", 2, 0);
            request.stream = stream;
            let mut text = String::from("<|message_model|><|content_text|>answer");
            if end {
                text.push_str(crucible_chat::inkling2::EOS_TOKEN);
            }
            let output = frames(&request, "inkling2", &text, [cut, text.len()], 1);
            let last = choice(output.last().unwrap());
            prop_assert_eq!(
                last.get("finish_reason").and_then(Value::as_str),
                Some(if end { "stop" } else { "length" })
            );
        }
    }

    fn choice(frame: &Value) -> &Value {
        &frame.get("choices").unwrap().as_list().unwrap()[0]
    }

    #[test]
    fn native_eos_id_needs_no_decoded_marker() {
        let mut request = Request::new("chat", "m", 2, 0);
        let text = "<|message_model|><|content_text|>水";
        let eos = i64::from(crucible_chat::inkling2::EOS_TOKEN_ID);
        for stream in [true, false] {
            request.stream = stream;
            let output = frames(&request, "inkling2", text, [text.len(); 2], eos);
            let reason = choice(output.last().unwrap()).get("finish_reason").and_then(Value::as_str);
            assert_eq!(reason, Some("stop"));
        }
    }

    #[test]
    fn native_eos_at_the_token_limit_is_a_stop() {
        let request = Request::new("chat", "m", 2, 0);
        let text = "<|message_model|><|content_text|>水<|content_model_end_sampling|>";
        let output = frames(&request, "inkling2", text, [0, text.len()], 1);
        assert_eq!(choice(&output[0]).get("finish_reason").and_then(Value::as_str), Some("stop"));
    }

    proptest! {
        #[test]
        fn split_output_matches_whole_reply(
            prefix in "[水🍏ab]{0,16}",
            suffix in prop::sample::select(&["", "止", "止🌎x"]),
            offsets in any::<[usize; 2]>(),
            chat in any::<bool>(),
        ) {
            let mut request = Request::new(if chat { "chat" } else { "completion" }, "m", 2, 0);
            request.stop = vec!["止🌎".into()];
            let text = prefix + suffix;
            let whole = frames(&request, "", &text, [0, text.len()], 1);
            let full = choice(&whole[0]);
            request.stream = true;
            request.include_usage = true;
            let mut stream = frames(&request, "", &text, offsets, 1);
            let usage = stream.pop().unwrap();
            prop_assert_eq!(
                pyjson::dumps(usage.get("usage").unwrap()),
                pyjson::dumps(whole[0].get("usage").unwrap())
            );
            let last = choice(stream.last().unwrap());
            let expected = text.split_once("止🌎");
            let visible = expected.map_or(text.as_str(), |(s, _)| s);
            let content = |v: &Value| {
                if chat {
                    v.get("content").and_then(Value::as_str).unwrap_or("").to_owned()
                } else {
                    v.as_str().unwrap().to_owned()
                }
            };
            let joined: String = stream
                .iter()
                .map(|v| content(choice(v).get(if chat { "delta" } else { "text" }).unwrap()))
                .collect();
            prop_assert_eq!(joined, visible);
            prop_assert_eq!(content(full.get(if chat { "message" } else { "text" }).unwrap()), visible);
            for result in [last, full] {
                prop_assert_eq!(
                    result.get("finish_reason").and_then(Value::as_str),
                    Some(if expected.is_some() { "stop" } else { "length" })
                );
                prop_assert_eq!(result.get("stop_reason").and_then(Value::as_str), expected.map(|_| "止🌎"));
            }
        }
    }

    #[test]
    fn a_hy4_tokenizer_selects_the_hy4_parsers() {
        assert_eq!(family_parsers(true, false), (Flavor::Hy4, "</think:opensource>"));
        // Python tests hy4 first.
        assert_eq!(family_parsers(true, true).0, Flavor::Hy4);
    }

    #[test]
    fn another_tokenizer_keeps_the_checkpoint_parsers() {
        assert_eq!(family_parsers(false, false), (Flavor::Checkpoint, THINK_END));
        assert_eq!(family_parsers(false, true), (Flavor::Qwen4, THINK_END));
    }

    #[test]
    fn glm5next_arms_think_splitter_even_when_enable_thinking_is_false() {
        assert_eq!(family_parsers_for(false, false, true, false), (Flavor::Glm5Next, THINK_END));
        assert_eq!(family_parsers_for(false, false, false, true), (Flavor::DeepseekV41, THINK_END));
        assert!(should_split_thinking(true, false, true));
        assert!(!should_split_thinking(true, false, false));
        assert!(!should_split_thinking(false, false, true));

        let mut split = ThinkSplitter::new(should_split_thinking(true, false, true), THINK_END, None);
        let (r1, c1) = split.feed("brief thought</think>Final answer.", None);
        let (r2, c2) = split.flush();
        assert_eq!(format!("{r1}{r2}"), "brief thought");
        assert_eq!(format!("{c1}{c2}"), "Final answer.");
    }

    #[test]
    fn thinking_off_prefill_reads_the_prompt_ids() {
        let (think, end_think) =
            (i64::from(crucible_chat::nemochonk::THINK), i64::from(crucible_chat::nemochonk::END_THINK));
        // The generation prompt of a thinking-off turn ends with the prefilled pair after [/INST] or [/TOOL_RESULTS].
        assert!(prefilled_empty_think(true, false, &[4, think, end_think]));
        assert!(prefilled_empty_think(true, false, &[8, think, end_think]));
        // A prompt ending with another message (system, developer, assistant) never prefilled the pair.
        assert!(!prefilled_empty_think(true, false, &[4, 100, 17, 18]));
        assert!(!prefilled_empty_think(true, false, &[think, end_think, 100]));
        // Thinking enabled, or a non-NemoChonk tokenizer, never prefills the pair.
        assert!(!prefilled_empty_think(true, true, &[4, think, end_think]));
        assert!(!prefilled_empty_think(false, false, &[4, think, end_think]));
    }

    #[test]
    fn stop_strings_preserved_for_nemochonk_tool_token_mask() {
        let mut req = Request::new("chat", "nemochonk", 16, 0);
        req.stop = vec!["END".into()];
        req.constraint = Some(crate::structured::nemochonk::forbid_tool_tokens().unwrap());
        assert_eq!(stop_strings(&req), vec!["END"]);

        // ANTHROPIC-03: JSON format constraints and auto tool_choice preserve stop_sequences.
        req.constraint = Some(Value::Dict(dict! {"kind" => "json_object", "spec" => "{}"}));
        assert_eq!(stop_strings(&req), vec!["END"]);

        req.constraint = Some(Value::Dict(dict! {"kind" => "json_schema", "spec" => "{}"}));
        assert_eq!(stop_strings(&req), vec!["END"]);

        req.tools = vec![Value::Dict(dict! {"type" => "function", "function" => dict! {"name" => "f"}})];
        req.tool_choice = Value::str("auto");
        req.constraint = Some(Value::Dict(dict! {"kind" => "structural_tag", "spec" => "{}"}));
        assert_eq!(stop_strings(&req), vec!["END"]);

        // Forced tool call and triggered_suffix structural_tag grammars still suppress stop strings.
        req.tool_choice = Value::str("required");
        assert!(stop_strings(&req).is_empty());

        req.tools.clear();
        req.tool_choice = Value::str("auto");
        assert!(stop_strings(&req).is_empty());
    }

    /// The reply reader works as without a grammar, because the engine can open the request without it.
    #[test]
    fn an_implicit_call_syntax_does_not_change_the_reply_reader() {
        let mut req = Request::new("chat", "nemochonk", 16, 0);
        req.stop = vec!["END".into()];
        req.tools = vec![Value::Dict(dict! {"type" => "function", "function" => dict! {"name" => "f"}})];
        req.tool_choice = Value::str("auto");
        let tag = dict! {"kind" => "structural_tag", "spec" => "{}"};
        for (implicit, template) in [(true, false), (false, true)] {
            let mut constraint = tag.clone();
            if implicit {
                constraint.insert("implicit".into(), Value::Int(1));
            }
            req.constraint = Some(Value::Dict(constraint));
            assert_eq!(matches!(call_forms(&req), CallForms::Template), template);
            assert_eq!(tool_request(&req).constraint, template);
            assert_eq!(stop_strings(&req), vec!["END"]);
        }
    }

    #[test]
    fn a_muse_glimmer_reply_gives_the_content_that_its_messages_mark() {
        let text = "<|start|>assistant to=commentary<|message|>I read `main.rs` first. <|eom|><|start|>assistant to=user<|message|>It has one bug.\n<|eot|>";
        for stream in [false, true] {
            let mut request = Request::new("chat", "m", 16, 0);
            request.stream = stream;
            let output = frames(&request, "muse_glimmer", text, [text.len() / 2, text.len()], 1);
            let content: String = output
                .iter()
                .filter_map(|c| choice(c).get(if stream { "delta" } else { "message" })?.get("content")?.as_str())
                .collect();
            let marks = crucible_chat::muse_glimmer::reply_marks(text, &content).expect("the content of the reply");
            let starts: Vec<_> = marks.iter().map(|(at, _)| &content[*at..]).collect();
            assert_eq!(starts, ["I read `main.rs` first. It has one bug.\n", "It has one bug.\n"], "stream {stream}");
        }
    }

    #[test]
    fn atem_respects_string_schemas_before_strict_validation() {
        for strict in [true, false] {
            let mut r = Request::new("chat", "m", 128, 0);
            let mut function = pyjson::loads(r##"{"name":"lookup","parameters":{"type":"object",
                "$defs":{"id":{"type":"string"}},"properties":{"id":{"$ref":"#/$defs/id"},"n":{"type":"integer"}}}}"##)
                .unwrap().as_dict().unwrap().clone();
            function.insert("strict".into(), Value::Bool(strict));
            r.tools = vec![Value::Dict(dict! {"type" => "function", "function" => function})];
            for raw in ["12345", "true", "null", "[1,2]", r#"{"k":1}"#, r#""literal""#, " 42 "] {
                let text = format!(r#" to=lookup<|message|><atem:function_calls><atem:invoke name="lookup"><atem:parameter name="id">{raw}</atem:parameter><atem:parameter name="n">7</atem:parameter></atem:invoke></atem:function_calls><|eot|>"#);
                let out = frames(&r, "muse_glimmer", &text, [text.len() / 2, text.len()], 1);
                let msg = choice(&out[0]).get("message").unwrap();
                let calls = msg.get("tool_calls").and_then(Value::as_list).expect("valid ATEM calls");
                let args = calls[0].get("function").unwrap().get("arguments").unwrap().as_str().unwrap();
                let parsed = pyjson::loads(args).unwrap();
                assert_eq!(parsed.get("id").and_then(Value::as_str), Some(raw));
                assert!(matches!(parsed.get("n"), Some(Value::Int(7))));
            }
        }
    }

    #[test]
    fn native_replies_preserve_reasoning_leading_and_trailing_whitespace() {
        let reasoning = "\n  plan step 1\n  ";
        let cases = [
            ("deepseekv41", format!("{reasoning}</think>answer")),
            (
                "inkling2",
                format!(
                    "<|message_model|><|content_thinking|>{reasoning}<|end_message|><|message_model|><|content_text|>answer<|content_model_end_sampling|>"
                ),
            ),
            (
                "muse_glimmer",
                format!(
                    "<|start|>assistant to=self<|message|>{reasoning}<|eom|><|start|>assistant to=user<|message|>answer<|eot|>"
                ),
            ),
        ];
        for (family, text) in cases {
            let mut whole_req = Request::new("chat", "m", 16, 0);
            whole_req.enable_thinking = true;
            let whole = frames(&whole_req, family, &text, [0, text.len()], 1);
            let msg = choice(&whole[0]).get("message").unwrap();
            assert_eq!(
                msg.get("reasoning_content").and_then(Value::as_str),
                Some(reasoning),
                "{family} non-streaming must preserve reasoning whitespace verbatim"
            );
            assert_eq!(msg.get("content").and_then(Value::as_str), Some("answer"), "{family}");

            let mut stream_req = whole_req.clone();
            stream_req.stream = true;
            let chunks = frames(&stream_req, family, &text, [text.len() / 2, text.len()], 1);
            let streamed_reasoning: String = chunks
                .iter()
                .filter_map(|c| choice(c).get("delta")?.get("reasoning_content")?.as_str())
                .collect();
            assert_eq!(streamed_reasoning, reasoning, "{family} streaming reasoning must match verbatim");
        }

        // Non-verbatim Qwen4/default path keeps existing strip behavior.
        let mut qwen_req = Request::new("chat", "m", 16, 0);
        qwen_req.enable_thinking = true;
        let qwen_text = format!("{reasoning}</think>answer");
        let qwen_whole = frames(&qwen_req, "qwen4", &qwen_text, [0, qwen_text.len()], 1);
        assert_eq!(
            choice(&qwen_whole[0]).get("message").unwrap().get("reasoning_content").and_then(Value::as_str),
            Some("plan step 1")
        );
    }

    #[test]
    fn conclude_clears_held_group_when_ignore_eos_hits_length_limit() {
        let mut request = Request::new("chat", "m", 2, 0);
        request.ignore_eos = true;
        request.tools = vec![Value::Dict(dict! {"type" => "function", "function" => dict! {"name" => "lookup"}})];
        let eos = crucible_chat::inkling2::EOS_TOKEN;
        let answer = format!("<|message_model|><|content_text|>Hello{eos} world<|end_message|><|message_model|>");
        let open = format!("{answer}<|content_invoke_tool_json|>{{\"name\":\"lookup\",\"args\":{{");
        let muse = " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke>\
                    </atem:function_calls><|eot|>";
        let hello = format!("Hello{eos} world");
        for (family, text, content) in [
            ("inkling2", open.clone(), hello.as_str()),
            ("inkling2", format!("{open}}}}}<|end_message|>"), &hello),
            ("muse_glimmer", muse.into(), ""),
        ] {
            for stream in [false, true] {
                request.stream = stream;
                request.include_usage = stream;
                for offset in (0..=text.len()).filter(|at| text.is_char_boundary(*at)) {
                    let output = frames(&request, family, &text, [offset, text.len()], 1);
                    let last = pyjson::dumps(output.last().unwrap());
                    let note = format!("{family} stream {stream} cut {offset}: {last}");
                    let choices: Vec<_> = output
                        .iter()
                        .filter_map(|frame| frame.get("choices").and_then(Value::as_list)?.first())
                        .collect();
                    let reason = choices.last().and_then(|c| c.get("finish_reason")).and_then(Value::as_str);
                    assert_eq!(reason, Some("length"), "{note}");
                    let shown: String = choices
                        .iter()
                        .filter_map(|c| c.get(if stream { "delta" } else { "message" })?.get("content")?.as_str())
                        .collect();
                    assert_eq!(shown, content, "{note}");
                    let usage = output.last().and_then(|frame| frame.get("usage")).expect("usage");
                    assert!(usage.get("tool_call_fallback").is_none(), "{note}");
                }
            }
        }
    }

    #[test]
    fn muse_glimmer_ignore_eos_continues_past_mid_stream_eot_and_eos() {
        use crucible_chat::muse_glimmer::{EOS_TOKEN, EOS_TOKEN_ID, EOT_TOKEN, EOT_TOKEN_ID};

        struct SeqTokenizer(Vec<(i64, String)>);
        impl Backend for SeqTokenizer {
            fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
                unreachable!()
            }
        }
        impl Tokenizer for SeqTokenizer {
            fn has(&self, _: &str) -> bool {
                false
            }
            fn flag(&self, name: &str) -> bool {
                name == "muse_glimmer"
            }
            fn encode(&self, _: &Request) -> Res<Vec<i64>> {
                unreachable!()
            }
            fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
                unreachable!()
            }
            fn render_chat(&self, _: &Request) -> Res<String> {
                unreachable!()
            }
            fn stream(&self) -> Res<StreamState> {
                Ok(Value::Null.into())
            }
            fn step(&self, _: &StreamState, token: i64) -> Res<String> {
                Ok(self.0.iter().find(|(id, _)| *id == token).map(|(_, s)| s.clone()).unwrap_or_default())
            }
            fn decode(&self, ids: &[i64]) -> Res<String> {
                Ok(ids
                    .iter()
                    .map(|id| self.0.iter().find(|(t, _)| t == id).map(|(_, s)| s.as_str()).unwrap_or(""))
                    .collect())
            }
        }

        let eot = i64::from(EOT_TOKEN_ID);
        let eos = i64::from(EOS_TOKEN_ID);
        let cases = [
            (
                "decoded-stop-tokens-and-literal-markers",
                vec![
                    (1000, " to=user<|message|>".into()),
                    (1001, "Hello".into()),
                    (eot, EOT_TOKEN.into()),
                    (1002, " after-eot ".into()),
                    (eos, EOS_TOKEN.into()),
                    (1003, " after-eos ".into()),
                    (1004, EOT_TOKEN.into()),
                    (1005, "+".into()),
                    (1006, EOS_TOKEN.into()),
                    (1007, "!".into()),
                ],
                format!("Hello after-eot  after-eos {EOT_TOKEN}+{EOS_TOKEN}!"),
            ),
            (
                "delayed-utf8-prefix-before-stop-token",
                vec![
                    (1000, " to=user<|message|>".into()),
                    (1001, "Hi".into()),
                    (eot, format!("\u{FFFD}{EOT_TOKEN}")),
                    (1002, "!".into()),
                ],
                "Hi\u{FFFD}!".into(),
            ),
        ];

        for (label, pieces, expected) in &cases {
            for stream in [false, true] {
                let mut request = Request::new("chat", "m", pieces.len() as i64, 0);
                request.ignore_eos = true;
                request.stream = stream;
                let tok = Arc::new(SeqTokenizer(pieces.clone()));
                let log = Arc::new(StderrLog);
                let service = Service::new(tok.clone(), tok, Default::default(), None, None, log.clone());
                let mut wire = Wire {
                    conn: Box::new(Capture(vec![])),
                    response_started: false,
                    close_connection: false,
                    last_write: 0.0,
                    jobs: vec![],
                    client_request_id: None,
                    log,
                    canary: false,
                };
                let mut response = CompletionResponse::new(&service, &request, &[1], None).unwrap();
                response.start(&mut wire).unwrap();
                for (id, _) in pieces {
                    response.token(&mut wire, &service, *id, Value::Null).unwrap();
                }
                response.finish(&mut wire, &service, &dict! {"finish_reason" => "length"}).unwrap();
                let raw = wire.conn.into_any().downcast::<Capture>().unwrap().0;
                let body = String::from_utf8(raw).unwrap();
                let frames: Vec<Value> = if !stream {
                    vec![pyjson::loads(&body).unwrap()]
                } else {
                    body.strip_suffix("data: [DONE]\n\n")
                        .unwrap()
                        .split_terminator("\n\n")
                        .map(|s| pyjson::loads(s.strip_prefix("data: ").unwrap()).unwrap())
                        .collect()
                };
                let content: String = frames
                    .iter()
                    .filter_map(|f| choice(f).get(if stream { "delta" } else { "message" })?.get("content")?.as_str())
                    .collect();
                let reason = choice(frames.last().unwrap()).get("finish_reason").and_then(Value::as_str);
                assert_eq!(content, *expected, "{label} stream={stream}");
                assert_eq!(reason, Some("length"), "{label} stream={stream}");
            }
        }
    }
}
