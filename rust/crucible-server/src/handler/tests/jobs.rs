//! An engine that answers each submitted job from a script, so a test can follow a reply over its continuations.
use super::*;
use crucible_chat::deepseekv41::DSML;
use crucible_chat::nemochonk::{ARGS, END_THINK, SPECIALS, THINK, TOOL_CALLS};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const NATIVE: [(u32, &str); 6] = [
    (2, ""),
    (4, "[/INST]"),
    (TOOL_CALLS, "[TOOL_CALLS]"),
    (ARGS, "[ARGS]"),
    (THINK, "[THINK]"),
    (END_THINK, "[/THINK]"),
];

#[derive(Clone)]
pub(super) enum Turn {
    /// The pieces of a job and its finish reason.
    Reply(Vec<String>, &'static str),
    /// submit fails with this HTTP status.
    Refused(u16),
    /// The engine reports this error after the pieces.
    Broken(Vec<String>),
}

pub(super) fn turn(pieces: &[&str], reason: &'static str) -> Turn {
    Turn::Reply(pieces.iter().map(|p| p.to_string()).collect(), reason)
}

/// What the handler did with a job.
#[derive(Default)]
pub(super) struct Watch {
    /// The events that it took.
    pub taken: AtomicUsize,
    /// It read the last event of the job.
    pub done: AtomicBool,
    pub cancelled: AtomicBool,
}

struct Watched(JobRef, Arc<Watch>);

impl Job for Watched {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        assert!(!self.1.cancelled.load(Ordering::SeqCst), "a read of a cancelled job");
        self.1.taken.fetch_add(1, Ordering::SeqCst);
        let event = self.0.next_event(timeout)?;
        let token = event.as_ref().is_some_and(|event| event.get("id").is_some());
        self.1.done.store(!token, Ordering::SeqCst);
        Ok(event)
    }
    fn cancel(&self) {
        self.1.cancelled.store(true, Ordering::SeqCst);
    }
    fn bounded_at(&self) -> Value {
        self.0.bounded_at()
    }
}

pub(super) struct Seen {
    pub job: Arc<Watch>,
    /// No earlier job of the request was still in work.
    pub alone: bool,
    pub ids: Vec<i64>,
    /// ids as text.
    pub text: String,
    pub request: Request,
    pub options: Dict,
}

pub(super) type Submissions = Arc<Mutex<Vec<Seen>>>;

pub(super) struct Jobs {
    family: &'static str,
    table: Vec<String>,
    turns: Mutex<VecDeque<Turn>>,
    close: Vec<String>,
    constrained: bool,
    /// A job ends at the think cap, as in the serial backend. Else the handler closes the thought of a live job.
    pub bounds: bool,
    /// --streams
    pub streams: i64,
    pub pro: Option<Dict>,
    pub think_end: Option<i64>,
    /// The backend has continue_job, and its client leaves while the handler prepares the continuation.
    pub leaves: Option<Arc<Recorder>>,
    seen: Submissions,
}

struct Bounded(JobRef, i64);

impl Job for Bounded {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        self.0.next_event(timeout)
    }
    fn cancel(&self) {}
    fn bounded_at(&self) -> Value {
        Value::Int(self.1)
    }
}

pub(super) const PROMPT: &str = "<prompt>";

impl Jobs {
    pub(super) fn new(
        family: &'static str,
        turns: &[Turn],
        close: &[&str],
        constrained: bool,
        seen: Submissions,
    ) -> Self {
        let mut table = vec![PROMPT.to_string()];
        let close: Vec<String> = close.iter().map(|s| s.to_string()).collect();
        let pieces = turns.iter().flat_map(|t| match t {
            Turn::Reply(pieces, _) | Turn::Broken(pieces) => pieces.clone(),
            Turn::Refused(_) => vec![],
        });
        for piece in close.iter().cloned().chain(pieces).chain(["<|im_".into(), "end|>".into()]) {
            if !table.contains(&piece) {
                table.push(piece);
            }
        }
        Self {
            family,
            table,
            turns: Mutex::new(turns.to_vec().into()),
            close,
            constrained,
            bounds: false,
            pro: None,
            streams: 1,
            think_end: None,
            leaves: None,
            seen,
        }
    }

    pub(super) fn with_think_end(mut self, piece: &str) -> Self {
        if !self.table.iter().any(|p| p == piece) {
            self.table.push(piece.to_string());
        }
        self.think_end = Some(self.id(piece));
        self
    }

    fn id(&self, piece: &str) -> i64 {
        let control = NATIVE.iter().find(|(_, s)| self.family == "nemochonk" && *s == piece).map(|(id, _)| *id);
        i64::from(control.unwrap_or_else(|| SPECIALS + self.table.iter().position(|p| p == piece).unwrap() as u32))
    }

    /// The ID of a DeepSeek control that the script uses.
    fn control(&self, piece: &str) -> Option<i64> {
        (self.family == "deepseekv41" && self.table.iter().any(|p| p == piece)).then(|| self.id(piece))
    }

    fn piece(&self, id: i64) -> String {
        let control = NATIVE.iter().find(|(c, _)| i64::from(*c) == id).map(|(_, s)| s.to_string());
        control.unwrap_or_else(|| self.table[id as usize - SPECIALS as usize].clone())
    }

    /// The end-of-turn token has no text.
    fn text(&self, id: i64) -> String {
        Some(self.piece(id)).filter(|piece| piece != EOS).unwrap_or_default()
    }

    fn events(&self, pieces: &[String]) -> VecDeque<Value> {
        pieces.iter().map(|p| Value::Dict(dict! {"event" => "token", "id" => self.id(p)})).collect()
    }
}

impl Tokenizer for Jobs {
    fn is_stop(&self, token: i64) -> Res<bool> {
        let piece = self.piece(token);
        Ok(piece == EOS || (self.family == "nemochonk" && token == 2))
    }
    fn has(&self, name: &str) -> bool {
        match name {
            "think_close_ids" => !self.close.is_empty(),
            "think_end_id" => self.think_end.is_some(),
            "end_of_turn_text_ids" => self.family != "nemochonk",
            _ => false,
        }
    }
    fn end_of_turn_text_ids(&self, _: i64) -> Res<Option<Vec<i64>>> {
        Ok(Some(vec![self.id("<|im_"), self.id("end|>")]))
    }
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        if let Some(record) = &self.leaves {
            record.0.lock().unwrap().left = true;
        }
        Ok(self.close.iter().map(|p| self.id(p)).collect())
    }
    fn flag(&self, name: &str) -> bool {
        name == self.family
    }
    fn think_end_id(&self) -> Value {
        self.think_end.or_else(|| self.control("</think>")).map_or(Value::Null, Value::Int)
    }
    fn deepseek_dsml_id(&self) -> Option<u32> {
        self.control(DSML).map(|id| id as u32)
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(vec![self.id(PROMPT)])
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
        Ok(self.text(token))
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| self.text(id)).collect())
    }
}

impl Backend for Jobs {
    fn experimental_pro(&self) -> Option<(&Dict, f64, bool)> {
        self.pro.as_ref().map(|ready| (ready, 4.0, false))
    }
    fn choice_slots(&self) -> i64 {
        self.streams
    }
    fn constraint_ready(&self) -> bool {
        self.constrained
    }
    fn has_continue_job(&self) -> bool {
        self.leaves.is_some()
    }
    fn continue_job(&self, first: &JobRef, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let next = self.submit(ids, request, options)?;
        first.cancel();
        Ok(next)
    }
    fn continue_job_checked(
        &self,
        first: &JobRef,
        ids: &[i64],
        request: &Request,
        options: &Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> Res<JobRef> {
        if gone() {
            return Err(Fail::Gone("BrokenPipeError"));
        }
        self.continue_job(first, ids, request, options)
    }
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let watch = Arc::new(Watch::default());
        let mut seen = self.seen.lock().unwrap();
        let ended = |job: &Watch| job.done.load(Ordering::SeqCst) || job.cancelled.load(Ordering::SeqCst);
        let alone = seen.iter().all(|earlier| ended(&earlier.job));
        seen.push(Seen {
            job: watch.clone(),
            alone,
            ids: ids.to_vec(),
            text: self.decode(ids)?,
            request: request.clone(),
            options: options.clone(),
        });
        drop(seen);
        let turn = self.turns.lock().unwrap().pop_front().expect("one job more than the script has");
        let job: Res<JobRef> = match turn {
            Turn::Refused(status) => Err(ApiError::status("The queue is full.", status).into()),
            Turn::Broken(pieces) => {
                let mut events = self.events(&pieces);
                events.push_back(Value::Dict(dict! {"event" => "error", "error" => "constraint_replay: broken"}));
                Ok(Arc::new(Events(Mutex::new(events))))
            }
            Turn::Reply(mut pieces, mut reason) => {
                let cap = match options.get("think_cap") {
                    Some(Value::Int(cap)) if self.bounds && *cap < request.max_tokens => Some(*cap),
                    _ => None,
                };
                let limit = cap.unwrap_or(request.max_tokens) as usize;
                if pieces.len() > limit {
                    let rest = pieces.split_off(limit);
                    if cap.is_some() {
                        self.turns.lock().unwrap().push_front(Turn::Reply(rest, reason));
                    }
                    reason = "length";
                }
                let mut events = self.events(&pieces);
                events.push_back(Value::Dict(dict! {"event" => "done", "finish_reason" => reason,
                "prompt_tokens" => ids.len(), "completion_tokens" => pieces.len()}));
                let job: JobRef = Arc::new(Events(Mutex::new(events)));
                Ok(match cap {
                    Some(cap) => Arc::new(Bounded(job, cap)),
                    None => job,
                })
            }
        };
        Ok(Arc::new(Watched(job?, watch)))
    }
}
