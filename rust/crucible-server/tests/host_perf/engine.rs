//! In-process batch-v1 peer. Include both line codecs, the worker, and client queues in the timing.
use crucible_chat::{pyjson, Value};
use crucible_server::dict;
use crucible_server::sched::error::SchedResult;
use crucible_server::sched::lines::LineSink;
use crucible_server::sched::link::{parse_event_line, EngineLink};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::Duration;

pub const CONTEXT: i64 = 32768;
pub const STREAMS: i64 = 16;

struct Turn {
    prompt: usize,
    left: i64,
    count: i64,
}

#[derive(Default)]
struct State {
    turns: HashMap<i64, Turn>,
    events: VecDeque<Value>,
}

pub struct Engine {
    state: Mutex<State>,
    step: Duration,
}

fn int(v: &Value) -> i64 {
    let Value::Int(id) = v else { panic!("expected integer") };
    *id
}

impl State {
    fn event(&mut self, line: &str) {
        self.events.push_back(parse_event_line(line.as_bytes()).unwrap());
    }
    fn open(&mut self, id: i64, request: &Value) {
        let turn = Turn {
            prompt: request.get("ids").unwrap().as_list().unwrap().len(),
            left: int(request.get("max_tokens").unwrap()),
            count: 0,
        };
        assert!(self.turns.insert(id, turn).is_none());
        self.event(&format!(r#"{{"event":"opened","request_id":{id},"slot_generation":1,"slot_context":{CONTEXT}}}"#));
    }
    fn token(&mut self, id: i64) {
        let turn = self.turns.get_mut(&id).unwrap();
        let token = turn.count % 2;
        turn.left -= 1;
        turn.count += 1;
        let done = turn.left == 0;
        self.event(&format!(r#"{{"event":"token","request_id":{id},"slot_generation":1,"id":{token}}}"#));
        if done {
            let Turn { prompt, count, .. } = self.turns.remove(&id).unwrap();
            self.event(&format!(r#"{{"event":"done","request_id":{id},"slot_generation":1,"prompt_tokens":{prompt},"completion_tokens":{count},"finish_reason":"length"}}"#));
        }
    }
}

impl Engine {
    pub fn new(step: Duration) -> Self {
        let mut state = State::default();
        state.events.push_back(Value::Dict(dict! {
            "event" => "ready", "protocol" => "batch-v1", "streams" => STREAMS,
            "context" => CONTEXT, "prefill_rows" => 4096i64, "prefill_batch" => true,
            "prefill_batch_rows" => 32768i64,
            "slot_contexts" => Value::List(vec![Value::Int(CONTEXT); STREAMS as usize])
        }));
        Self { state: Mutex::new(state), step }
    }
}

impl EngineLink for Engine {
    fn send(&self, line: &str) -> SchedResult<()> {
        let command = pyjson::loads(line).unwrap();
        let op = command.get("op").unwrap().as_str().unwrap();
        let id = || int(command.get("request_id").unwrap());
        let mut state = self.state.lock().unwrap();
        match op {
            "open" => state.open(id(), command.get("request").unwrap()),
            "close" => {
                state.turns.remove(&id());
            }
            "prefill" | "spec_step" => state.token(id()),
            "prefill_batch" | "step" | "verify_step" => {
                if op != "prefill_batch" && !self.step.is_zero() {
                    std::thread::sleep(self.step);
                }
                for id in command.get("request_ids").unwrap().as_list().unwrap() {
                    state.token(int(id));
                }
            }
            other => panic!("unexpected op {other}"),
        }
        state.event(&format!(r#"{{"event":"batch_end","op":"{op}"}}"#));
        Ok(())
    }
    fn recv(&self, _: f64) -> Option<Value> {
        self.state.lock().unwrap().events.pop_front()
    }
    fn pid(&self) -> Option<u32> {
        None
    }
    fn poll(&self) -> Option<i64> {
        None
    }
    fn wait(&self, _: f64) -> Option<i64> {
        Some(0)
    }
    fn shutdown(&self, _: f64, _: &dyn LineSink) -> SchedResult<()> {
        Ok(())
    }
    fn join_reader(&self, _: f64) -> bool {
        true
    }
}
