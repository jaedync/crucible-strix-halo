//! n > 1: one submission for all choices, and one thread for each choice. A choice runs the same code as a reply with
//! one choice (think cap, end-of-turn guard, tool-call retry), but its frames go to the thread of the request. That
//! thread writes them in the order in which they come, so a slow choice does not hold the others.
use super::*;
use crate::active_requests::Entry;
use crate::conn::Conn;
use crate::response::ChoiceEnd;
use crate::service::Log;
use crucible_chat::surrogates;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// The frames that can wait for a slow client. A full channel holds the choices, as a full socket does.
const WAITING_FRAMES: usize = 64;

enum Message {
    Frame(Vec<u8>),
    End(usize, Res<ChoiceEnd>),
}

/// Every job of the request, also the continuations and retries that a choice adds. When the request ends early, all of
/// them stop at once, and a job that comes later stops immediately.
#[derive(Default)]
pub(super) struct Group {
    gone: AtomicBool,
    jobs: Mutex<Vec<JobRef>>,
}

impl Group {
    pub(super) fn add(&self, job: &JobRef) {
        let mut jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        if self.gone.load(Ordering::SeqCst) {
            job.cancel();
        }
        jobs.push(job.clone());
    }

    pub(super) fn running_prompts(&self) -> Vec<waiting::Prompt> {
        let jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        jobs.iter().filter_map(waiting::running_prompt).collect()
    }

    /// The engine opened one of the jobs.
    pub(super) fn opened(&self) -> bool {
        self.jobs.lock().unwrap_or_else(PoisonError::into_inner).iter().any(waiting::opened)
    }

    pub(super) fn cancel(&self) {
        let jobs = self.jobs.lock().unwrap_or_else(PoisonError::into_inner);
        self.gone.store(true, Ordering::SeqCst);
        jobs.iter().for_each(|job| job.cancel());
    }
}

/// The wire of one choice.
struct ChoiceConn {
    messages: SyncSender<Message>,
    group: Arc<Group>,
}

impl Conn for ChoiceConn {
    fn send_response(&mut self, _: u16) {}
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Res<()> {
        self.messages.send(Message::Frame(data.to_vec())).map_err(|_| Fail::Gone("BrokenPipeError"))
    }
    fn client_gone(&mut self) -> bool {
        self.group.gone.load(Ordering::SeqCst)
    }
    fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
        Ok(vec![])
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

/// The prompt that the choices share.
pub(super) struct Shared<'a> {
    pub prompt_ids: &'a [i64],
    /// The options of a continuation.
    pub options: &'a Dict,
    pub cap: &'a Option<ThinkCap>,
}

struct Choice<'a> {
    service: &'a Service,
    shared: &'a Shared<'a>,
    index: usize,
    request: Request,
    job: JobRef,
    base: Dict,
    conn: ChoiceConn,
    client_request_id: Option<String>,
    log: Arc<dyn Log>,
    /// The tokens of all choices, for the cancel line.
    tokens: &'a AtomicUsize,
    /// The place of the whole request in GET /v1/requests.
    entry: Option<Arc<Entry>>,
    surrogates: Option<u32>,
}

impl Choice<'_> {
    fn serve(self) {
        let _block = surrogates::Scope::request();
        surrogates::set(self.surrogates);
        let messages = self.conn.messages.clone();
        let group = self.conn.group.clone();
        let wire = Wire {
            conn: Box::new(self.conn),
            response_started: false,
            close_connection: false,
            last_write: monotonic(),
            jobs: vec![self.job],
            client_request_id: self.client_request_id,
            log: self.log,
            canary: false,
        };
        let incoming = Incoming { command: "POST".into(), path: String::new(), headers: None };
        let mut handler = Handler::new(self.service, wire, incoming);
        handler.group = Some(group);
        handler.tracked = requests::Tracked::part_of(self.entry);
        let (request, shared) = (&self.request, self.shared);
        let run = || handler.serve_choice(request, shared, self.base, self.index);
        let end = catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|_| Err(Fail::unexpected("Panic", "a choice")));
        self.tokens.fetch_add(handler.output.as_ref().map_or(0, |o| o.ids.len()), Ordering::SeqCst);
        let ended = end.is_ok();
        let sent = messages.send(Message::End(self.index, end)).is_ok();
        handler.wire.jobs.iter().for_each(|job| job.cancel());
        if ended && sent {
            handler.capture_turn(request, shared.prompt_ids);
        }
    }
}

impl Handler<'_> {
    /// The reply loop of one choice, on its own thread.
    fn serve_choice(&mut self, request: &Request, shared: &Shared, base: Dict, index: usize) -> Res<ChoiceEnd> {
        let mut output = CompletionResponse::new(self.service, request, shared.prompt_ids, None)?;
        output.join(base, index);
        self.output = Some(output);
        let job = self.wire.jobs[0].clone();
        let first = self.wait_event(&job, true)?;
        self.complete(request, shared.prompt_ids, first, shared.options, shared.cap.clone())?;
        let end = self.output.as_mut().and_then(CompletionResponse::take_end);
        end.ok_or_else(|| Fail::unexpected("RuntimeError", "a choice without an end"))
    }

    /// Submit the choices of the request and send their reply.
    pub(super) fn serve_choices(
        &mut self,
        request: &Request,
        first_options: &Dict,
        shared: Shared,
        adapted: Option<String>,
        started: &mut bool,
    ) -> Res<()> {
        let service = self.service;
        let requests = request.choices();
        let mut output = CompletionResponse::before_submit(service, request, shared.prompt_ids, None)?;
        output.adapted = adapted;
        let base = output.base.clone();
        self.output = Some(output);
        self.wire.last_write = monotonic();
        let submit =
            service.backend.submit_choices(shared.prompt_ids, &requests, first_options, &mut self.gone_in_submit());
        let jobs = submit?;
        jobs.iter().for_each(|job| self.tracked.add(job));
        self.wire.jobs.extend(jobs.iter().cloned());
        self.with_output(|o, _, s| o.start_text(s))?;
        self.tracked.check()?;
        if requested(request).is_none() {
            self.with_output(|o, w, _| o.headers(w))?;
        }
        *started = self.out().headers_sent;
        let group = Arc::new(Group::default());
        jobs.iter().for_each(|job| group.add(job));
        let tokens = AtomicUsize::new(0);
        let (messages, frames) = sync_channel(WAITING_FRAMES);
        let count = jobs.len();
        let choices: Vec<Choice> = std::iter::zip(requests, jobs)
            .enumerate()
            .map(|(index, (request, job))| Choice {
                service,
                shared: &shared,
                index,
                request,
                job,
                base: base.clone(),
                conn: ChoiceConn { messages: messages.clone(), group: group.clone() },
                client_request_id: self.wire.client_request_id.clone(),
                log: self.wire.log.clone(),
                tokens: &tokens,
                entry: self.tracked.entry(),
                surrogates: surrogates::active(),
            })
            .collect();
        drop(messages);
        let result = std::thread::scope(|scope| {
            let spawned = choices.into_iter().try_for_each(|choice| {
                self.tracked.check()?;
                let name = format!("choice-{}", choice.index);
                let spawn = std::thread::Builder::new().name(name).spawn_scoped(scope, move || choice.serve());
                spawn.map_err(|_| {
                    ApiError::status("The server cannot start a thread for each choice. Try again later.", 503)
                })?;
                Ok(())
            });
            let result = spawned.and_then(|()| self.relay(frames, count));
            if result.is_err() {
                // The scope waits for the threads. The receiver is closed, and idle() of each choice reads the group.
                group.cancel();
            }
            result
        });
        self.choice_tokens = tokens.into_inner();
        result
    }

    /// Write the frames of the choices as they come, then the end of the reply. The first error ends the reply.
    fn relay(&mut self, messages: Receiver<Message>, count: usize) -> Res<()> {
        let limits = crate::tunables::get();
        let poll = Duration::from_secs_f64(limits.poll_seconds);
        let mut ends: Vec<Option<ChoiceEnd>> = (0..count).map(|_| None).collect();
        while ends.iter().any(Option::is_none) {
            match messages.recv_timeout(poll) {
                Ok(Message::Frame(bytes)) => {
                    self.tracked.check()?;
                    self.with_output(|o, w, _| o.headers(w))?;
                    self.wire.write_sse(&bytes)?;
                }
                Ok(Message::End(index, end)) => ends[index] = Some(end?),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Fail::unexpected("RuntimeError", "a choice without an end"));
                }
            }
            self.check_client()?;
            self.keepalive(limits.keepalive_seconds)?;
        }
        self.tracked.settle()?;
        let ends = ends.into_iter().flatten().collect();
        self.with_output(|o, w, _| o.finish_choices(w, ends))
    }
}
