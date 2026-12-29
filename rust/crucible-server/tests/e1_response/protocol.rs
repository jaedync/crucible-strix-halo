//! Replay the wire events as a client. Each expected block must close before the next one starts.
use super::*;
use crucible_server::request::Request;
use crucible_server::wire::{Adapter, OutView};
use crucible_server::{dict, messages_api, responses_api};
use proptest::prelude::*;

#[derive(Debug)]
enum Block {
    Reasoning(String),
    Text(String),
    Call { id: String, arguments: String, truncated: bool },
}

#[derive(Debug)]
struct Turn {
    chunks: Vec<Dict>,
    blocks: Vec<Block>,
    prompt: i64,
    cached: i64,
    completion: i64,
    reasoning: i64,
    reason: &'static str,
    matched: bool,
}

impl Turn {
    fn new(prompt: i64, cached: i64, limit: bool, matched: bool) -> Self {
        Self {
            chunks: vec![],
            blocks: vec![],
            prompt,
            cached,
            completion: 0,
            reasoning: 0,
            reason: if limit { "length" } else { "stop" },
            matched,
        }
    }

    fn push(&mut self, delta: Dict) {
        self.chunks.push(dict! {"choices" => vec![Value::Dict(dict! {"delta" => delta})]});
        self.completion += 1;
    }

    fn text(&mut self, thinking: bool, pieces: &[String]) {
        let key = if thinking { "reasoning_content" } else { "content" };
        for piece in pieces {
            self.push(dict! {key => piece});
        }
        if thinking {
            self.reasoning += pieces.len() as i64;
        }
        let text = pieces.concat();
        // Empty deltas do not cause a channel transition.
        if !text.is_empty() {
            match (self.blocks.last_mut(), thinking) {
                (Some(Block::Reasoning(s)), true) | (Some(Block::Text(s)), false) => s.push_str(&text),
                _ => self.blocks.push(if thinking { Block::Reasoning(text) } else { Block::Text(text) }),
            }
        }
    }

    fn call(&mut self, index: usize, value: &str, cut: usize, truncated: bool) {
        let id = format!("call_{index}");
        let mut arguments = dumps(&Value::Dict(dict! {"path" => value}));
        if truncated {
            arguments.truncate(arguments.floor_char_boundary(1 + cut % (arguments.len() - 1)));
        }
        let (a, b) = arguments.split_at(arguments.floor_char_boundary(cut % (arguments.len() + 1)));
        let start = dict! {"index" => index, "id" => &id, "function" => dict! {"name" => "read", "arguments" => a}};
        let end = dict! {"index" => index, "function" => dict! {"arguments" => b}};
        for call in [start, end] {
            self.push(dict! {"tool_calls" => vec![Value::Dict(call)]});
        }
        self.blocks.push(Block::Call { id, arguments, truncated });
        if self.reason != "length" {
            self.reason = "tool_calls";
        }
    }

    fn stream(&self, adapter: &dyn Adapter, body: &Value) -> Vec<Value> {
        let mut sink = adapter.sink(&Request::new("chat", "test", 128, 7), body);
        let (mut w, buf) = wire();
        let matched = (self.matched && self.reason == "stop").then(|| "水".into());
        let view = OutView { prompt_count: self.prompt, matched, ..Default::default() };
        for chunk in &self.chunks {
            sink.chunk(&mut w, chunk, &view).unwrap();
        }
        let finish = dict! {"choices" => vec![Value::Dict(dict!{"finish_reason" => self.reason})]};
        sink.chunk(&mut w, &finish, &view).unwrap();
        let counts = dict! {"prompt_tokens" => self.prompt, "completion_tokens" => self.completion,
        "prompt_tokens_details" => dict! {"cached_tokens" => self.cached},
        "completion_tokens_details" => dict! {"reasoning_tokens" => self.reasoning}};
        sink.chunk(&mut w, &dict! {"choices" => Vec::<Value>::new(), "usage" => counts}, &view).unwrap();
        sink.done(&mut w, &view).unwrap();
        let raw = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        raw.strip_suffix("\n\n")
            .unwrap()
            .split("\n\n")
            .map(|frame| {
                let (name, data) = frame.split_once("\ndata: ").unwrap();
                let event = j(data);
                assert_eq!(name.strip_prefix("event: ").unwrap(), string(&event, "type"));
                event
            })
            .collect()
    }
}

fn string<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or_else(|| panic!("missing {key}: {v:?}"))
}

fn number(v: &Value, key: &str) -> i64 {
    let Some(Value::Int(n)) = v.get(key) else { panic!("missing {key}: {v:?}") };
    *n
}

struct Events<'a>(&'a [Value]);

impl<'a> Events<'a> {
    fn peek(&self) -> &str {
        string(&self.0[0], "type")
    }

    fn next(&mut self, kind: &str) -> &'a Value {
        assert_eq!(self.peek(), kind);
        let (event, rest) = self.0.split_first().unwrap();
        self.0 = rest;
        event
    }

    fn indexed(&mut self, kind: &str, index: usize) -> &'a Value {
        let event = self.next(kind);
        let key = if kind.starts_with("response.") { "output_index" } else { "index" };
        assert_eq!(number(event, key), index as i64);
        event
    }

    fn next_event(&mut self) -> &'a Value {
        let (event, rest) = self.0.split_first().expect("unexpected end of stream");
        self.0 = rest;
        event
    }

    fn message_block(&mut self, index: usize, block: &Block, omitted: bool, buffered: bool) {
        let start = self.indexed("content_block_start", index).get("content_block").unwrap();
        let (kind, key, text) = match block {
            Block::Reasoning(s) => ("thinking", "thinking", if omitted { "" } else { s.as_str() }),
            Block::Text(s) => ("text", "text", s.as_str()),
            Block::Call { id, arguments, .. } => {
                assert_eq!(string(start, "id"), id);
                assert_eq!(string(start, "name"), "read");
                ("tool_use", "partial_json", arguments.as_str())
            }
        };
        assert_eq!(string(start, "type"), kind);
        let mut joined = String::new();
        let mut signature = false;
        let mut pieces = 0;
        while self.peek() == "content_block_delta" {
            assert!(!signature);
            let delta = self.indexed("content_block_delta", index).get("delta").unwrap();
            if string(delta, "type") == "signature_delta" {
                assert_eq!(string(delta, "signature"), "");
                signature = true;
            } else {
                let expected = if kind == "tool_use" { "input_json_delta".into() } else { format!("{kind}_delta") };
                assert_eq!(string(delta, "type"), expected);
                joined.push_str(string(delta, key));
                pieces += 1;
            }
        }
        assert!(pieces > 0);
        if (buffered && kind == "tool_use") || (omitted && kind == "thinking") {
            assert_eq!(pieces, 1);
        }
        assert_eq!(signature, kind == "thinking");
        assert_eq!(joined, text);
        self.indexed("content_block_stop", index);
    }
}

// A sink has one open block. A late argument cannot extend a block the client already closed.
fn check_late_arguments(adapter: &dyn Adapter, buffered: bool) {
    let body = Value::Dict(dict! {"tools" => vec![Value::Dict(dict! {
        "name" => "read", "eager_input_streaming" => !buffered
    })]});
    let mut sink = adapter.sink(&Request::new("chat", "test", 128, 7), &body);
    let (mut w, buf) = wire();
    let view = OutView { prompt_count: 1, matched: None, ..Default::default() };
    let mut turn = Turn::new(1, 0, false, false);
    turn.call(0, "a", 1, false);
    turn.call(1, "b", 1, false);
    for i in [0, 2] {
        sink.chunk(&mut w, &turn.chunks[i], &view).unwrap();
    }
    let before = buf.lock().unwrap().len();
    let result = sink.chunk(&mut w, &turn.chunks[1], &view);
    assert_eq!(buf.lock().unwrap().len(), before, "wrote a delta after block close");
    let Err(Fail::Api(error)) = result else { panic!("expected an API error, got {result:?}") };
    assert_eq!(error.status, 500);
}

#[test]
fn responses_accept_late_arguments_while_parallel_calls_stay_open() {
    let body = Value::Dict(dict! {"tools" => vec![Value::Dict(dict! {
        "name" => "read", "eager_input_streaming" => true
    })]});
    let mut sink = responses_api::adapter().sink(&Request::new("chat", "test", 128, 7), &body);
    let (mut w, buf) = wire();
    let view = OutView { prompt_count: 1, matched: None, ..Default::default() };
    let mut turn = Turn::new(1, 0, false, false);
    turn.call(0, "a", 1, false);
    turn.call(1, "b", 1, false);
    for i in [0, 2] {
        sink.chunk(&mut w, &turn.chunks[i], &view).unwrap();
    }
    let before = buf.lock().unwrap().len();
    sink.chunk(&mut w, &turn.chunks[1], &view).expect("late arguments for an open call");
    let added = String::from_utf8(buf.lock().unwrap()[before..].to_vec()).unwrap();
    assert!(added.contains("event: response.function_call_arguments.delta"), "{added}");
    sink.done(&mut w, &view).unwrap();
    let raw = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
    assert_eq!(raw.matches("event: response.output_item.done").count(), 2, "{raw}");
}

#[test]
fn messages_reject_late_arguments() {
    check_late_arguments(messages_api::adapter().as_ref(), false);
}

#[test]
fn messages_do_not_buffer_a_closed_calls_arguments_into_the_next_call() {
    check_late_arguments(messages_api::adapter().as_ref(), true);
}

fn response_block_fields(block: &Block) -> (&'static str, &'static str, &str, bool) {
    match block {
        Block::Reasoning(text) => ("reasoning", "reasoning_text", text, false),
        Block::Text(text) => ("message", "output_text", text, false),
        Block::Call { arguments, .. } => ("function_call", "function_call_arguments", arguments, true),
    }
}

fn check_responses(turn: &Turn) {
    let frames = turn.stream(responses_api::adapter().as_ref(), &j("{}"));
    for (seq, event) in frames.iter().enumerate() {
        assert_eq!(number(event, "sequence_number"), seq as i64);
    }
    let mut events = Events(&frames);
    let created = events.next("response.created").get("response").unwrap();
    assert_py_eq(created, events.next("response.in_progress").get("response").unwrap());
    let incomplete = turn.reason == "length";
    let mut ids: Vec<Option<String>> = vec![None; turn.blocks.len()];
    let mut joined: Vec<String> = vec![String::new(); turn.blocks.len()];
    let mut done_text: Vec<Option<String>> = vec![None; turn.blocks.len()];
    let mut parts: Vec<Option<Value>> = vec![None; turn.blocks.len()];
    let mut items: Vec<Option<Value>> = vec![None; turn.blocks.len()];
    let (mut added, mut done_items) = (0usize, 0usize);
    loop {
        let kind = events.peek().to_string();
        if kind == "response.completed" || kind == "response.incomplete" {
            break;
        }
        let event = events.next_event();
        let index = number(event, "output_index") as usize;
        let block = turn.blocks.get(index).expect("event output_index within blocks");
        let (item_kind, channel, text, is_call) = response_block_fields(block);
        match kind.as_str() {
            "response.output_item.added" => {
                assert_eq!(index, added, "output items must be added in block order");
                if index > 0 && turn.blocks[..index].iter().all(|b| !matches!(b, Block::Call { .. })) {
                    assert_eq!(done_items, index, "completed non-call items must close incrementally");
                }
                added += 1;
                let item = event.get("item").unwrap();
                let id = string(item, "id").to_string();
                assert_eq!(string(item, "status"), "in_progress");
                assert_eq!(string(item, "type"), item_kind);
                if let Block::Call { id: call_id, .. } = block {
                    assert_eq!(string(item, "call_id"), call_id);
                    assert_eq!(string(item, "name"), "read");
                }
                ids[index] = Some(id);
                if !is_call {
                    let part_event = events.next_event();
                    assert_eq!(string(part_event, "type"), "response.content_part.added");
                    assert_eq!(number(part_event, "output_index") as usize, index);
                    assert_eq!(number(part_event, "content_index"), 0);
                    assert_eq!(string(part_event, "item_id"), ids[index].as_deref().unwrap());
                    let part = part_event.get("part").unwrap();
                    assert_eq!(string(part, "type"), channel);
                    assert_eq!(string(part, "text"), "");
                }
            }
            "response.content_part.done" | "response.content_part.added" => panic!("unexpected {kind}"),
            _ if kind.starts_with("response.") && kind.ends_with(".delta") => {
                assert_eq!(kind, format!("response.{channel}.delta"));
                assert_eq!(string(event, "item_id"), ids[index].as_deref().unwrap());
                if !is_call {
                    assert_eq!(number(event, "content_index"), 0);
                }
                let delta = string(event, "delta");
                assert!(!delta.is_empty());
                joined[index].push_str(delta);
            }
            _ if kind != "response.output_item.done"
                && kind.starts_with("response.")
                && kind.ends_with(".done") =>
            {
                assert_eq!(kind, format!("response.{channel}.done"));
                assert_eq!(string(event, "item_id"), ids[index].as_deref().unwrap());
                if !is_call {
                    assert_eq!(number(event, "content_index"), 0);
                }
                let value = string(event, if is_call { "arguments" } else { "text" });
                assert_eq!(value, text);
                assert_eq!(joined[index], value);
                done_text[index] = Some(value.to_string());
                if !is_call {
                    let part_event = events.next_event();
                    assert_eq!(string(part_event, "type"), "response.content_part.done");
                    assert_eq!(number(part_event, "output_index") as usize, index);
                    assert_eq!(number(part_event, "content_index"), 0);
                    assert_eq!(string(part_event, "item_id"), ids[index].as_deref().unwrap());
                    let part = part_event.get("part").unwrap();
                    assert_eq!(string(part, "type"), channel);
                    assert_eq!(string(part, "text"), value);
                    parts[index] = Some(part.clone());
                }
            }
            "response.output_item.done" => {
                assert_eq!(index, done_items, "items must finish in block order");
                let cut_call = matches!(block, Block::Call { truncated: true, .. });
                let item = event.get("item").unwrap().clone();
                let item_incomplete = cut_call || (incomplete && index + 1 == turn.blocks.len());
                assert_eq!(string(&item, "type"), item_kind);
                assert_eq!(string(&item, "id"), ids[index].as_deref().unwrap());
                assert_eq!(string(&item, "status"), if item_incomplete { "incomplete" } else { "completed" });
                assert_eq!(joined[index], text);
                assert_eq!(done_text[index].as_deref(), Some(text));
                if is_call {
                    assert_eq!(string(&item, "name"), "read");
                    assert_eq!(string(&item, "arguments"), text);
                    if let Block::Call { id, .. } = block {
                        assert_eq!(string(&item, "call_id"), id);
                    }
                } else {
                    let part = parts[index].as_ref().expect("content part done");
                    assert_py_eq(item.get("content").unwrap(), &Value::List(vec![part.clone()]));
                }
                items[index] = Some(item);
                done_items += 1;
            }
            other => panic!("unexpected event {other}"),
        }
    }
    assert_eq!(done_items, turn.blocks.len());
    let items: Vec<Value> = items.into_iter().map(Option::unwrap).collect();
    let status = if incomplete { "incomplete" } else { "completed" };
    let reply = events.next(&format!("response.{status}")).get("response").unwrap();
    assert!(events.0.is_empty());
    assert_eq!(string(reply, "status"), status);
    assert_eq!(string(reply, "id"), string(created, "id"));
    assert_py_eq(reply.get("output").unwrap(), &Value::List(items));
    let usage = reply.get("usage").unwrap();
    assert_eq!(number(usage, "input_tokens"), turn.prompt);
    assert_eq!(number(usage, "output_tokens"), turn.completion);
    assert_eq!(number(usage, "total_tokens"), turn.prompt + turn.completion);
    assert_eq!(number(usage.get("input_tokens_details").unwrap(), "cached_tokens"), turn.cached);
    assert_eq!(number(usage.get("output_tokens_details").unwrap(), "reasoning_tokens"), turn.reasoning);
}

fn check_messages(turn: &Turn, omitted: bool, buffered: bool) {
    let display = if omitted { "omitted" } else { "summarized" };
    let tool = Value::Dict(dict! {"name" => "read", "eager_input_streaming" => !buffered});
    let body = Value::Dict(dict! {"thinking" => dict! {"display" => display}, "tools" => vec![tool]});
    let frames = turn.stream(messages_api::adapter().as_ref(), &body);
    let mut events = Events(&frames);
    let start = events.next("message_start").get("message").unwrap();
    assert_eq!(number(start.get("usage").unwrap(), "output_tokens"), 0);
    events.next("ping");
    for (i, block) in turn.blocks.iter().enumerate() {
        events.message_block(i, block, omitted, buffered);
    }
    let final_event = events.next("message_delta");
    let usage = final_event.get("usage").unwrap();
    assert_eq!(number(usage, "input_tokens"), turn.prompt - turn.cached);
    assert_eq!(number(usage, "cache_read_input_tokens"), turn.cached);
    assert_eq!(number(usage, "output_tokens"), turn.completion);
    let delta = final_event.get("delta").unwrap();
    let reason = match turn.reason {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ if turn.matched => "stop_sequence",
        _ => "end_turn",
    };
    assert_eq!(string(delta, "stop_reason"), reason);
    assert_eq!(delta.get("stop_sequence").unwrap().as_str(), (reason == "stop_sequence").then_some("水"));
    events.next("message_stop");
    assert!(events.0.is_empty());
}

proptest! {
    #[test]
    fn events_replay_the_same_turn(
        sections in prop::collection::vec(prop::collection::vec("(?s).{0,8}", 0..4), 0..5),
        calls in prop::collection::vec(("(?s).{0,12}", any::<usize>()), 0..4),
        prompt in 0i64..5000, cached in 0i64..5000, limit in any::<bool>(), matched in any::<bool>(),
        omitted in any::<bool>(), buffered in any::<bool>(), fallback in any::<bool>(),
    ) {
        let mut turn = Turn::new(prompt, cached.min(prompt), limit, matched);
        for (i, pieces) in sections.iter().enumerate() {
            turn.text(i % 2 == 0, pieces);
        }
        for (i, (value, cut)) in calls.iter().enumerate() {
            let truncated = limit && fallback && i + 1 == calls.len();
            turn.call(i, value, *cut, truncated);
            if truncated {
                turn.text(false, &[format!("<tool_call>partial{value}")]);
            }
        }
        check_responses(&turn);
        check_messages(&turn, omitted, buffered);
    }
}
