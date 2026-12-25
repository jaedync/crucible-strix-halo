//! What a /v1/messages client reads: the blocks of a reply, from the events of a stream or from one JSON body.
use super::client::Received;
use crucible_chat::pyjson;
use crucible_server::sched::lines::int_of;
use crucible_server::Value;

#[derive(Debug, Default, PartialEq)]
pub struct Reply {
    pub status: Option<u16>,
    /// The kind and the content of each block.
    pub blocks: Vec<(String, String)>,
    pub stop: String,
    pub output_tokens: i64,
    /// The prompt tokens, from the cache or not.
    pub prompt_tokens: i64,
    pub error: Option<String>,
}

fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

fn count(usage: &Value, key: &str) -> i64 {
    int_of(usage.get(key)).unwrap_or(0)
}

impl Reply {
    pub fn read(received: &Received, stream: bool) -> Reply {
        let mut reply = Reply { status: received.status, ..Reply::default() };
        let text = std::str::from_utf8(&received.bytes).expect("UTF-8");
        if stream && received.status == Some(200) {
            reply.read_stream(text);
        } else {
            reply.read_body(&pyjson::loads(text).expect("a JSON body"));
        }
        reply
    }

    fn read_usage(&mut self, usage: &Value) {
        self.output_tokens = count(usage, "output_tokens");
        self.prompt_tokens = ["input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"]
            .iter()
            .map(|key| count(usage, key))
            .sum();
    }

    fn read_body(&mut self, body: &Value) {
        if text(body, "type") == "error" {
            self.error = Some(pyjson::dumps(body));
            return;
        }
        for block in body.get("content").and_then(Value::as_list).unwrap_or_default() {
            let kind = text(block, "type");
            let content = match kind {
                "tool_use" => call(text(block, "name"), &pyjson::dumps(block.get("input").unwrap_or(&Value::Null))),
                _ => text(block, kind).to_string(),
            };
            self.blocks.push((kind.into(), content));
        }
        self.stop = text(body, "stop_reason").into();
        self.read_usage(body.get("usage").expect("usage"));
    }

    /// The events must be in the order of the Messages API: a start, whole blocks with ascending indices, one delta with
    /// the stop reason, one stop.
    fn read_stream(&mut self, stream: &str) {
        let events: Vec<Value> = stream
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(|l| pyjson::loads(l).expect("an event"))
            .collect();
        let (mut started, mut open, mut ended) = (false, false, false);
        for event in &events {
            let kind = text(event, "type");
            assert!(!ended, "{kind} after the end of the stream");
            assert_eq!(started, kind != "message_start" && !(kind == "error" && !started), "{kind}: {stream}");
            let index = int_of(event.get("index"));
            match kind {
                "message_start" => started = true,
                "ping" => {}
                "content_block_start" => {
                    assert!(!open && index == Some(self.blocks.len() as i64), "{stream}");
                    open = true;
                    let block = event.get("content_block").expect("a block");
                    self.blocks.push((text(block, "type").into(), text(block, "name").into()));
                }
                "content_block_delta" => {
                    assert!(open && index == Some(self.blocks.len() as i64 - 1), "{stream}");
                    let delta = event.get("delta").expect("a delta");
                    let content = &mut self.blocks.last_mut().expect("a block").1;
                    for key in ["text", "thinking", "partial_json"] {
                        content.push_str(text(delta, key));
                    }
                }
                "content_block_stop" => {
                    assert!(open, "{stream}");
                    open = false;
                }
                "message_delta" => {
                    assert!(!open && self.stop.is_empty(), "{stream}");
                    self.stop = text(event.get("delta").expect("a delta"), "stop_reason").into();
                    self.read_usage(event.get("usage").expect("usage"));
                }
                "message_stop" => ended = true,
                "error" => {
                    self.error = Some(pyjson::dumps(event));
                    ended = true;
                }
                other => panic!("event {other}"),
            }
        }
        assert!(ended, "the stream has no end: {stream}");
    }
}

fn call(name: &str, input: &str) -> String {
    format!("{name}{input}")
}
