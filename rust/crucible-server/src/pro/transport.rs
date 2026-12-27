//! Branch replies never reach the client. Feed the selected token sequence through the normal response parser once,
//! with usage for the entire search. Adapters receive the aggregate before converting to their own format.
use super::Sample;
use crate::conn::Conn;
use crate::error::{ApiError, Res};
use crate::wire::{OutView, Sink, Wire};
use crate::{dict, Dict, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct Usage {
    pub completion: i64,
    pub reasoning: i64,
    branches: Vec<Value>,
}

impl Usage {
    pub fn add(&mut self, sample: &Sample, record: bool) {
        self.completion += sample.ids.len() as i64;
        self.reasoning += sample.reasoning_tokens;
        if record {
            self.branches.push(Value::Dict(dict! {
                "content" => sample.answer.as_str(),
                "finish_reason" => if sample.capped { "length" } else { "stop" },
                "min_win_conf" => sample.confidence,
                "forked" => sample.forked,
                "think_moe_top_k" => sample.route,
                "prompt_tokens" => sample.prompt_tokens as i64,
                "completion_tokens" => sample.ids.len() as i64,
            }));
        }
    }

    fn apply(&self, data: &mut Dict) {
        let Some(Value::Dict(usage)) = data.get_mut("usage") else { return };
        let Some(Value::Int(prompt)) = usage.get("prompt_tokens") else { return };
        let total = *prompt + self.completion;
        usage.insert("total_tokens".into(), Value::Int(total));
        usage.insert("completion_tokens".into(), Value::Int(self.completion));
        usage.insert("completion_tokens_details".into(), Value::Dict(dict! {"reasoning_tokens" => self.reasoning}));
        if !self.branches.is_empty() {
            let metrics = dict! {"pro_branches" => Value::List(self.branches.clone())};
            usage.insert("crucible_metrics".into(), Value::Dict(metrics));
        }
    }

    pub fn sink(self, adapter: Option<Box<dyn Sink>>) -> Box<dyn Sink> {
        Box::new(Aggregate { usage: self, adapter })
    }
}

struct Aggregate {
    usage: Usage,
    adapter: Option<Box<dyn Sink>>,
}

impl Sink for Aggregate {
    fn delegate_input_buffering(&mut self) -> Option<&std::collections::HashSet<String>> {
        self.adapter.as_mut()?.delegate_input_buffering()
    }

    fn chunk(&mut self, wire: &mut Wire, body: &Dict, out: &OutView) -> Res<()> {
        let mut packet;
        let data = if body.contains_key("usage") {
            packet = body.clone();
            self.usage.apply(&mut packet);
            &packet
        } else {
            body
        };
        match &mut self.adapter {
            Some(inner) => inner.chunk(wire, data, out),
            None => wire.sse(&Value::Dict(data.clone())),
        }
    }

    fn done(&mut self, wire: &mut Wire, out: &OutView) -> Res<()> {
        match &mut self.adapter {
            Some(inner) => inner.done(wire, out),
            None => wire.sse(&Value::str("[DONE]")),
        }
    }

    fn reply(&mut self, body: &Value, out: &OutView) -> Value {
        let mut data = body.clone();
        if let Value::Dict(packet) = &mut data {
            self.usage.apply(packet);
        }
        match &mut self.adapter {
            Some(inner) => inner.reply(&data, out),
            None => data,
        }
    }
}

/// Use a private connection even for the synthesis pass. Until it completes, a truncated answer can need a fallback.
pub(crate) struct PrivateConn(pub Arc<AtomicBool>);

impl Conn for PrivateConn {
    fn send_response(&mut self, _: u16) {}
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        if bytes != b"null" {
            return Err(ApiError::status("Unexpected branch output.", 500).into());
        }
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        self.0.load(Ordering::Acquire)
    }
    fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
        Err(ApiError::status("Unexpected branch input.", 500).into())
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

#[derive(Default, Clone)]
pub(crate) struct Capture(Arc<AtomicBool>);

impl Capture {
    pub fn complete(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

impl Sink for Capture {
    fn reply(&mut self, body: &Value, _: &OutView) -> Value {
        let reason = body
            .get("choices")
            .and_then(Value::as_list)
            .and_then(|rows| rows.first())
            .and_then(|row| row.get("finish_reason"))
            .and_then(Value::as_str);
        self.0.store(reason == Some("stop"), Ordering::Release);
        Value::Null
    }

    fn chunk(&mut self, _: &mut Wire, _: &Dict, _: &OutView) -> Res<()> {
        Err(ApiError::status("Unexpected branch stream.", 500).into())
    }

    fn done(&mut self, _: &mut Wire, _: &OutView) -> Res<()> {
        Err(ApiError::status("Unexpected branch stream end.", 500).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ordinary_client_receives_totals_but_not_alternative_content() {
        let mut usage = Usage::default();
        let private = Sample { ids: vec![1, 2], answer: "private alternative".into(), ..Default::default() };
        usage.add(&private, false);
        let mut sink = usage.sink(None);
        let packet = Value::Dict(dict! {"usage" => Value::Dict(dict! {"prompt_tokens" => 4i64})});
        let reply = sink.reply(&packet, &OutView::default());
        let counters = reply.get("usage").unwrap();
        assert_eq!(crate::pyval::as_int(counters.get("total_tokens")), Some(6));
        assert!(counters.get("crucible_metrics").is_none());
        assert!(!crate::pyval::dumps_ascii(&reply).contains("private alternative"));
    }

    #[test]
    fn uncaptured_and_truncated_finishes_are_incomplete() {
        let mut capture = Capture::default();
        assert!(!capture.complete());
        for reason in ["length", "tool_calls", "stop"] {
            let choices = Value::List(vec![Value::Dict(dict! {"finish_reason" => reason})]);
            assert!(capture.reply(&Value::Dict(dict! {"choices" => choices}), &OutView::default()).is_null());
            assert_eq!(capture.complete(), reason == "stop");
        }
    }

    #[test]
    fn bill_each_pass_and_record_only_requested_branch_finals() {
        let mut usage = Usage::default();
        for i in 0..6 {
            let row = Sample {
                answer: format!("answer {i}"),
                decisions: "internal note".into(),
                ids: vec![0; 12],
                reasoning_tokens: 8,
                ..Default::default()
            };
            usage.add(&row, i < 4);
        }
        let mut data = dict! {"usage" => Value::Dict(dict! {"prompt_tokens" => 52i64})};
        usage.apply(&mut data);
        let result = data.get("usage").unwrap();
        assert_eq!(crate::pyval::as_int(result.get("total_tokens")), Some(124));
        assert_eq!(crate::pyval::as_int(result.get("completion_tokens")), Some(72));
        let metrics = result.get("crucible_metrics").unwrap();
        let trials = metrics.get("pro_branches").unwrap().as_list().unwrap();
        assert_eq!(trials.len(), 4);
        assert!(!crate::pyval::dumps_ascii(metrics).contains("internal note"));
    }
}
