//! The HTTP side: a connection in memory, the backend that runs the scheduler while a handler waits, and the tokenizer of a
//! model that opens its own thoughts.
use super::model::{FIXED, WORD, WORDS};
use super::world::{World, CONTEXT};
use crucible_chat::nemochonk::{ARGS, END_THINK, EOS, THINK, TOOL_CALLS};
use crucible_server::conn::Conn;
use crucible_server::error::{Fail, Res};
use crucible_server::request::Request;
use crucible_server::sched::backend::SubmitOptions;
use crucible_server::sched::batch_backend::{batch_continue, batch_submit};
use crucible_server::sched::job::SchedJob;
use crucible_server::sched::sync::lock;
use crucible_server::service::Log;
use crucible_server::traits::{Backend, Job, JobRef, Load, SamplingLimits, StreamState, Tokenizer};
use crucible_server::{Dict, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Passes without progress before a poll of the handler ends.
const IDLE_PASSES: usize = 8;

/// What the client received.
#[derive(Default)]
pub struct Received {
    pub status: Option<u16>,
    pub bytes: Vec<u8>,
    writes: usize,
}

pub struct MemoryConn {
    pub body: Vec<u8>,
    pub received: Arc<Mutex<Received>>,
    pub gone: Arc<AtomicBool>,
    /// The write that fails.
    pub breaks_at: Option<usize>,
}

impl Conn for MemoryConn {
    fn send_response(&mut self, code: u16) {
        lock(&self.received).status = Some(code);
    }
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Result<(), Fail> {
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Result<(), Fail> {
        let mut received = lock(&self.received);
        received.writes += 1;
        if self.breaks_at.is_some_and(|n| received.writes >= n) {
            self.gone.store(true, Ordering::Relaxed);
            return Err(Fail::Gone("BrokenPipeError"));
        }
        received.bytes.extend_from_slice(data);
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        self.gone.load(Ordering::Relaxed)
    }
    fn read_body(&mut self, _: usize) -> Result<Vec<u8>, Fail> {
        Ok(std::mem::take(&mut self.body))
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

pub struct Quiet;

impl Log for Quiet {
    fn emit(&self, _: &str) {}
    fn stderr(&self, _: &str) {}
}

/// A job whose reader runs the scheduler: there is no worker thread, so the order of events is a function of the seed.
struct Driven {
    job: Arc<SchedJob>,
    world: Arc<World>,
}

impl Job for Driven {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        let mut idle = 0;
        while idle < IDLE_PASSES {
            if let Some(event) = self.job.events.get_nowait() {
                return Ok(Some(event));
            }
            idle = if self.world.pass() { 0 } else { idle + 1 };
            if self.world.one_in(16) {
                return Ok(None); // the poll of the handler ends, so it looks for its client
            }
        }
        self.world.clock.advance(timeout.min(0.5));
        Ok(None)
    }
    fn cancel(&self) {
        Job::cancel(self.job.as_ref());
    }
    fn turn(&self) -> Value {
        self.job.turn()
    }
    fn set_turn(&self, key: &str, value: Value) {
        self.job.set_turn(key, value);
    }
    fn think_cap(&self) -> Value {
        self.job.think_cap()
    }
    fn clear_think_cap(&self) {
        self.job.clear_think_cap();
    }
    fn session_key(&self) -> Option<u64> {
        Job::session_key(self.job.as_ref())
    }
}

/// The batched backend without its thread.
pub struct Host {
    pub world: Arc<World>,
    pub jobs: Mutex<HashMap<usize, (JobRef, Arc<SchedJob>)>>,
}

fn key(job: &JobRef) -> usize {
    Arc::as_ptr(job) as *const () as usize
}

impl Host {
    fn drive(&self, job: Arc<SchedJob>) -> JobRef {
        let driven: JobRef = Arc::new(Driven { job: job.clone(), world: self.world.clone() });
        lock(&self.jobs).insert(key(&driven), (driven.clone(), job));
        driven
    }
}

impl Backend for Host {
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let job = batch_submit(&self.world.shared, ids, request, &SubmitOptions::from_dict(options))?;
        Ok(self.drive(job))
    }
    fn has_continue_job(&self) -> bool {
        true
    }
    fn continue_job(&self, first: &JobRef, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let first = lock(&self.jobs)[&key(first)].1.clone();
        let next = batch_continue(&self.world.shared, &first, ids, request, &SubmitOptions::from_dict(options))?;
        Ok(self.drive(next))
    }
    fn context(&self) -> Value {
        Value::Int(CONTEXT)
    }
    fn health_load(&self) -> Load {
        let (active, queued) = self.world.shared.request_load();
        Load { active, queued, sessions: Some(3) }
    }
    fn sampling_limits(&self) -> SamplingLimits {
        self.world.shared.config().sampling_limits()
    }
    fn model_vocab(&self) -> Res<i64> {
        Ok(self.model_info_vocab())
    }
    fn model_info_vocab(&self) -> i64 {
        self.world.shared.config().model.vocab
    }
}

/// NemoChonk with a small vocabulary. A prompt has one token for each four bytes of its messages.
pub struct NemoWords;

impl Tokenizer for NemoWords {
    fn has(&self, name: &str) -> bool {
        matches!(name, "think_close_ids" | "think_end_id")
    }
    fn flag(&self, name: &str) -> bool {
        name == "nemochonk"
    }
    fn encode(&self, request: &Request) -> Res<Vec<i64>> {
        let text: String = request.messages.iter().map(crucible_chat::pyjson::dumps).collect();
        let words = text.as_bytes().chunks(4).map(|c| WORD + c.iter().map(|b| i64::from(*b)).sum::<i64>() % WORDS);
        Ok([1].into_iter().chain(words).chain([4]).collect())
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!("no case has an image")
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        unreachable!("no case asks for the text of a prompt")
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        let control = [(THINK, "[THINK]"), (END_THINK, "[/THINK]"), (TOOL_CALLS, "[TOOL_CALLS]"), (ARGS, "[ARGS]")];
        if let Some((_, text)) = control.iter().find(|(id, _)| i64::from(*id) == token) {
            return Ok(text.to_string());
        }
        Ok(match usize::try_from(token - WORD - WORDS) {
            Ok(n) => FIXED[n].to_string(),
            Err(_) if token == i64::from(EOS) => String::new(),
            Err(_) => format!("w{} ", token - WORD),
        })
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        ids.iter().map(|id| self.step(&Value::Null.into(), *id)).collect()
    }
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![WORD + WORDS + 2, WORD + WORDS + 3, i64::from(END_THINK)])
    }
    fn think_end_id(&self) -> Value {
        Value::Int(i64::from(END_THINK))
    }
    fn stop_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![i64::from(EOS)])
    }
}
