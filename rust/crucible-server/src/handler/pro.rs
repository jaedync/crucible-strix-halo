//! A scoped wave owns every job and continuation. The request thread alone owns the client connection.
use super::*;
use crate::active_requests::Entry;
use crate::pro::recipe::{self, Ready, Recipe};
use crate::pro::strategy::Domain;
use crate::pro::transport::{Capture, PrivateConn, Usage};
use crate::pro::{escalate, synthesize, Batch, Sample, Wave, OPENING};
use crucible_chat::surrogates;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::time::Duration;

#[derive(Default)]
struct Jobs {
    group: Arc<choices::Group>,
    gone: Arc<AtomicBool>,
}

impl Drop for Jobs {
    fn drop(&mut self) {
        self.gone.store(true, Ordering::Release);
        self.group.cancel();
    }
}

enum Progress {
    GrammarReady,
    Finished(usize, Box<Res<Sample>>),
}

struct Worker<'s> {
    service: &'s Service,
    wire: Wire,
    group: Arc<choices::Group>,
    request: Request,
    prompt: &'s [i64],
    extra: usize,
    cap: ThinkCap,
    options: &'s Dict,
    cue: Vec<i64>,
    surrogates: Option<u32>,
    entry: Option<Arc<Entry>>,
}

impl Worker<'_> {
    fn run(self, tx: &std::sync::mpsc::Sender<Progress>) -> Res<Sample> {
        let _scope = surrogates::Scope::request();
        surrogates::set(self.surrogates);
        let captured = Capture::default();
        let incoming = Incoming { command: "POST".into(), path: String::new(), headers: None };
        let mut h = Handler::new(self.service, self.wire, incoming);
        h.group = Some(self.group);
        h.pro_worker = true;
        h.tracked = requests::Tracked::part_of(self.entry);
        let sink = Some(Box::new(captured.clone()) as Box<dyn crate::wire::Sink>);
        let mut request = self.request;
        let mut cap = self.cap;
        h.output = Some(CompletionResponse::new(h.service, &request, self.prompt, sink)?);
        let (first, injected) = h.open_pro(&mut request, &mut cap, self.prompt, self.options, &self.cue)?;
        if requested(&request).is_some() {
            tx.send(Progress::GrammarReady).map_err(|_| Fail::Gone("BrokenPipeError"))?;
        }
        if let Some(event) = first {
            if injected == 0 && self.extra > 0 {
                h.complete_pro_direct(&request, self.prompt, event, self.options, cap)?;
            } else {
                h.complete(&request, self.prompt, event, self.options, Some(cap))?;
            }
        } else {
            h.end_early("stop", Some(&cap), true, self.prompt)?;
        }
        // A stop string can finish the HTTP reply while the engine is still decoding. Release it before waiting
        // for any siblings which might need this slot to reopen after an append refusal.
        h.wire.jobs.iter().for_each(|job| job.cancel());
        let mut output = h.output.take().expect("branch output");
        if injected != 0 {
            output.ids.drain(OPENING..OPENING + injected);
        }
        let answer = output.message.as_ref().and_then(|m| m.get("content")).and_then(Value::as_str).unwrap_or_default();
        let session = h.wire.jobs.last().and_then(|job| job.session_key());
        for key in h.wire.jobs.iter().filter_map(|job| job.session_key()) {
            // Stop resets eviction heat but permits an upgrade for the final response. Cancelled is terminal.
            h.service.backend.record_finish_outcome(key, "stop");
        }
        Ok(Sample {
            forked: matches!(h.wire.first_turn().get("forked"), Some(Value::Bool(true))),
            route: request.think_moe_top_k.unwrap_or_default(),
            prompt_tokens: self.prompt.len(),
            ids: output.ids,
            answer: answer.into(),
            capped: !captured.complete(),
            confidence: confidence(&h.wire.jobs[usize::from(injected != 0)..]),
            decisions: synthesize::decisions(&output.think.reasoning),
            reasoning_tokens: (output.reasoning_tokens - injected as i64).max(0),
            session,
        })
    }
}

impl Handler<'_> {
    fn append_strategy(&mut self, cue: &[i64]) -> Res<()> {
        self.with_output(|out, wire, service| {
            let before = out.think.reasoning.len();
            for &id in cue {
                out.token(wire, service, id, Value::Null)?;
            }
            // Retain the cue IDs for the engine, but never extract a decision from the framing itself.
            out.think.reasoning.truncate(before);
            Ok(())
        })?;
        self.tracked.leave_out(cue.len());
        Ok(())
    }

    fn open_pro(
        &mut self,
        request: &mut Request,
        cap: &mut ThinkCap,
        prompt: &[i64],
        base: &Dict,
        cue: &[i64],
    ) -> Res<(Option<Dict>, usize)> {
        let h = self;
        let job = h.wire.jobs[0].clone();
        if cue.is_empty() {
            return Ok((Some(h.wait_event(&job, true)?), 0));
        }
        for index in 0..OPENING {
            let event = h.wait_event(&job, index == 0)?;
            let token = h.service.validate_event(&event, index, prompt.len(), request, 0)?;
            let Some(token) = token else { return Ok((Some(event), 0)) };
            if h.service.tokenizer.is_stop(token)? {
                job.clear_think_cap();
                return Ok((Some(event), 0));
            }
            h.with_output(|o, w, s| o.token(w, s, token, Value::Null))?;
            if h.out().stopped() {
                job.cancel();
                return Ok((None, 0));
            }
        }
        // Never insert a strategy into answer content or an open tool call.
        if !h.out().thinking() || h.out().held_call().is_some() {
            job.clear_think_cap();
            return Ok((Some(h.wait_event(&job, false)?), 0));
        }
        h.append_strategy(cue)?;
        let extended = concat(prompt, &h.out().ids);
        let room = request.max_tokens - OPENING as i64;
        let follow = continuation_request(request, room, prompt, Some(true));
        let mut options = base.clone();
        constraint_start(request, prompt, &mut options);
        options.insert("think_cap".into(), Value::Int(cap.tokens - OPENING as i64));
        let next = h.service.backend.continue_job(&job, &extended, &follow, &options)?;
        h.push_job(next.clone());
        request.max_tokens += cue.len() as i64;
        cap.tokens += cue.len() as i64;
        Ok((Some(h.wait_event(&next, true)?), cue.len()))
    }

    fn complete_pro_direct(
        &mut self,
        request: &Request,
        prompt_ids: &[i64],
        first: Dict,
        options: &Dict,
        cap: ThinkCap,
    ) -> Res<()> {
        self.with_output(|o, w, _| o.start(w))?;
        let mut job = self.wire.jobs.last().expect("pro opening job").clone();
        let mut first_id = if self.wire.jobs.len() > 1 { self.out().ids.len() } else { 0 };
        let mut prompt_count = prompt_ids.len() + first_id;
        let mut event = first;
        let loop_guard_armed = self.guard_active(request);
        let mut loop_guard = loop_guard_armed.then(crate::thinking_loop::ThinkingLoopGuard::new);
        let mut tool_guard = self.tool_loop_guard(request);
        loop {
            let token = self.service.validate_event(&event, self.out().ids.len(), prompt_count, request, first_id)?;
            let Some(token) = token else {
                let Some(prompt) = self.resume_bounded(request, prompt_ids, &job, first_id, &event, options)? else {
                    break;
                };
                job = self.wire.jobs.last().expect("resumed job").clone();
                prompt_count = prompt.len();
                first_id = self.out().ids.len();
                event = self.wait_event(&job, true)?;
                continue;
            };
            let is_stop = !request.ignore_eos && self.service.tokenizer.is_stop(token)?;
            if is_stop {
                match self.keep_end_of_turn(
                    request,
                    prompt_ids,
                    prompt_count,
                    &job,
                    token,
                    first_id,
                    options,
                    Some(&cap),
                )? {
                    Some(Outcome::Ended) => return self.end_early("stop", Some(&cap), loop_guard_armed, prompt_ids),
                    Some(Outcome::Continued) => {
                        job = self.wire.jobs.last().expect("continued job").clone();
                        prompt_count = prompt_ids.len() + self.out().ids.len();
                        first_id = self.out().ids.len();
                        event = self.wait_event(&job, true)?;
                        continue;
                    }
                    None => {}
                }
            }
            let was_thinking = self.out().continues_thought(token);
            let crucible_t = event.get("crucible_t").cloned().unwrap_or(Value::Null);
            self.with_output(|o, w, s| o.token(w, s, token, crucible_t))?;
            let now_thinking = self.out().thinking();
            if now_thinking && !was_thinking {
                loop_guard = loop_guard_armed.then(crate::thinking_loop::ThinkingLoopGuard::new);
            }
            if !now_thinking && !job.think_cap().is_null() {
                job.clear_think_cap();
            }
            if self.out().stopped() {
                return self.end_early("stop", Some(&cap), loop_guard_armed, prompt_ids);
            }
            if !is_stop && now_thinking && self.can_close_thought(request) {
                let n = self.out().ids.len() as i64;
                let close = if n >= cap.tokens {
                    Some((ThinkCap { tokens: n, by: cap.by }, options.clone()))
                } else if was_thinking {
                    loop_guard.as_mut().and_then(|g| g.observe(token)).map(|t| {
                        let req_id = self.wire.request_id();
                        self.service.emit(&metrics::thinking_loop_guard_line(
                            &req_id,
                            n,
                            t.period,
                            t.repeats,
                            t.window_dup,
                        ));
                        if !job.think_cap().is_null() {
                            job.clear_think_cap();
                        }
                        let mut opts = options.clone();
                        opts.insert("log_turn".into(), Value::Bool(false));
                        (ThinkCap { tokens: n, by: "loop_guard" }, opts)
                    })
                } else {
                    None
                };
                if let Some((close_cap, close_opts)) = close {
                    let prompt = match self.close_thinking(request, prompt_ids, &close_cap, &close_opts)? {
                        ControlFlow::Break(reason) => {
                            return self.end_early(reason, Some(&cap), loop_guard_armed, prompt_ids)
                        }
                        ControlFlow::Continue(prompt) => prompt,
                    };
                    prompt_count = prompt.len();
                    job = self.wire.jobs.last().expect("closed thought job").clone();
                    first_id = self.out().ids.len();
                }
            }
            if !is_stop {
                if let Some(done) = self.end_tool_loop(&mut tool_guard, request, &job, token) {
                    event = done;
                    break;
                }
                // Path B kept the opening engine job sized for `budget + extra`; stop at exact `request.max_tokens`.
                if self.wire.jobs.len() == 1 && self.out().ids.len() as i64 >= request.max_tokens {
                    job.cancel();
                    return self.end_early("length", Some(&cap), loop_guard_armed, prompt_ids);
                }
            }
            let first_wait = first_id != 0 && self.out().ids.len() == first_id;
            event = self.wait_event(&job, first_wait)?;
        }
        let mut end = self.with_output(|o, _, s| o.conclude(s, &event));
        if let Ok(first) = &end {
            if let Some((done, retried)) = self.retry_tool_call(request, prompt_ids, options, &event, first)? {
                (event, end) = (done, Ok(retried));
                first_id = self.out().ids.len();
            }
        }
        self.tracked.settle()?;
        self.log_turn(Some(&cap), loop_guard_armed, prompt_ids, &event);
        let end = end?;
        if first_id != 0 || self.out().looped {
            event = self.opened_count(event, prompt_ids);
        }
        self.with_output(|o, w, s| o.deliver(w, s, &event, end))
    }
}

fn confidence(jobs: &[JobRef]) -> f64 {
    // The two-token opening is too short for a confidence window. Every decode segment after it must report.
    jobs.iter()
        .map(|job| match job.turn().get("min_win_conf") {
            Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => *v,
            Some(Value::Int(v)) if *v > 0 => *v as f64,
            _ => 0.0,
        })
        .reduce(f64::min)
        .unwrap_or(0.0)
}

impl Handler<'_> {
    pub(super) fn guard_active(&self, request: &Request) -> bool {
        (self.pro_worker || self.service.thinking_loop_guard_active(request))
            && self.service.tokenizer.has("think_close_ids")
    }

    /// The Stage 0 host supplies its trusted ready event and a length-calibrated threshold. Never use client fields.
    pub fn with_pro_ready(mut self, event: &Dict, high: f64, exact: bool) -> Self {
        self.pro_ready = Some(Ready::from_engine(event, high, exact));
        self
    }

    pub(super) fn pro_recipe(
        &self,
        request: &Request,
        body: &Value,
        opts: &crate::api::ValidateOptions,
    ) -> Res<Option<Recipe>> {
        if !request.model.split('-').any(|token| token == "pro") {
            return Ok(None);
        }
        let Some(body) = body.as_dict() else { return Ok(None) };
        let (_, mode) = crate::modifiers::resolve(body, opts)?;
        mode.pro.map(|n| recipe::resolve(self.service, self.pro_ready, request, n)).transpose().map_err(Fail::Api)
    }

    pub(super) fn serve_pro(&mut self, request: &Request, recipe: Recipe, adapted: Option<String>) -> Res<()> {
        let domain = Domain::detect(request);
        let service = self.service;
        let mut usage = Usage::default();
        let answer = escalate::run(recipe, domain, |wave| {
            let batch = wave.prepare(service, request, recipe, domain)?;
            if self.output.is_none() {
                let mut output = CompletionResponse::new(service, request, &batch.ids, None)?;
                output.adapted = adapted.clone();
                self.output = Some(output);
                // The upload and the plan are over. A refusal of the first wave keeps its HTTP status.
                self.wire.last_write = monotonic();
                self.tracked.set_prompt_tokens(batch.ids.len());
            }
            let rows = self.pro_wave(&wave, batch);
            // The group holds the jobs of the wave and their prompts.
            self.group = None;
            let rows = rows?;
            for row in &rows {
                usage.add(row, wave.phase.sampling() && request.crucible_metrics);
            }
            self.choice_tokens = usage.completion as usize;
            Ok(rows)
        })?;
        self.replay(request, answer, usage)
    }

    fn replay(&mut self, request: &Request, answer: Sample, usage: Usage) -> Res<()> {
        self.tracked.settle()?;
        let adapter = self.adapter.as_ref().map(|a| a.sink(request, &self.api_body));
        // Only the scout leader's cache count describes the original prompt. Messages reads it on message_start.
        let turn = self.wire.first_turn();
        let cached = crate::pyval::as_int(turn.get("opened_cached"));
        self.with_output(|o, w, s| {
            o.sink = Some(usage.sink(adapter));
            o.start(w)?;
            // Do not attribute timings or the final finish reason to an unrelated slot.
            w.jobs.clear();
            for token in answer.ids {
                o.token(w, s, token, Value::Null)?;
            }
            let reason = if answer.capped { "length" } else { "stop" };
            let mut event = dict! {"finish_reason" => reason};
            if let Some(count) = cached.filter(|n| (0..=o.prompt_count).contains(n)) {
                event.insert("cached_tokens".into(), Value::Int(count));
            }
            o.finish(w, s, &event)
        })?;
        if let Some(key) = answer.session {
            // The LRU has one increment operation, shared with tool continuations. This is not a wire finish reason.
            self.service.backend.record_finish_outcome(key, "tool_calls");
        }
        Ok(())
    }

    fn start_pro_stream(&mut self) -> Res<()> {
        if self.out().request.stream && !self.out().headers_sent {
            self.tracked.check()?;
            self.with_output(|out, wire, _| out.headers(wire))?;
            self.wire.write_sse(b": keepalive\n\n")?;
        }
        Ok(())
    }

    fn pro_wave(&mut self, wave: &Wave, batch: Batch) -> Res<Vec<Sample>> {
        self.idle()?;
        let mut options = batch.options.clone();
        let pause = if wave.phase.sampling() { OPENING as i64 } else { batch.cap.tokens };
        options.insert("think_cap".into(), Value::Int(pause));
        if self.wire.jobs.is_empty() {
            self.tracked.start(&mut options)?;
        }
        let service = self.service;
        let opening = batch.opening_requests();
        let jobs = service.backend.submit_choices(&batch.ids, &opening, &options, &mut self.gone_in_submit())?;
        let guard = Jobs::default();
        for job in &jobs {
            guard.group.add(job);
            self.tracked.add(job);
        }
        // Any branch of the wave can show that the engine works (keepalive).
        self.group = Some(guard.group.clone());
        self.tracked.check()?;
        if jobs.len() != wave.count {
            return Err(ApiError::status("The engine returned an incomplete pro wave.", 503).into());
        }
        if self.wire.jobs.is_empty() {
            self.wire.jobs.push(jobs[0].clone());
            if requested(&self.out().request).is_none() {
                self.start_pro_stream()?;
            }
        }
        let (send, receive) = channel();
        std::thread::scope(|scope| {
            // Drop inside the scope so errors and disconnects cancel jobs BEFORE the implicit join.
            let wave_jobs = guard;
            for (i, job) in jobs.into_iter().enumerate() {
                self.tracked.check()?;
                let worker = self.pro_worker(&batch, &wave_jobs, i, job);
                let tx = send.clone();
                let spawn = std::thread::Builder::new().name(format!("pro-{i}")).spawn_scoped(scope, move || {
                    let result = catch_unwind(AssertUnwindSafe(|| worker.run(&tx)))
                        .unwrap_or_else(|_| Err(Fail::unexpected("Panic", "a pro branch")));
                    // A closed receiver means another branch failed or the client disconnected.
                    drop(tx.send(Progress::Finished(i, Box::new(result))));
                });
                spawn.map_err(|_| ApiError::status("Cannot start a pro worker. Try again later.", 503))?;
            }
            drop(send);
            self.collect_pro(receive, wave.count)
        })
    }

    fn pro_worker<'a>(&self, batch: &'a Batch, guard: &Jobs, index: usize, job: JobRef) -> Worker<'a>
    where
        Self: 'a,
    {
        let wire = Wire {
            conn: Box::new(PrivateConn(guard.gone.clone())),
            response_started: false,
            close_connection: false,
            last_write: monotonic(),
            jobs: vec![job],
            client_request_id: self.wire.client_request_id.clone(),
            log: self.wire.log.clone(),
            canary: false,
        };
        Worker {
            service: self.service,
            wire,
            group: guard.group.clone(),
            request: batch.requests[index].clone(),
            prompt: &batch.ids,
            extra: batch.extra,
            cap: batch.cap.clone(),
            options: &batch.options,
            cue: batch.cues[index].clone(),
            surrogates: surrogates::active(),
            entry: self.tracked.entry(),
        }
    }

    fn collect_pro(&mut self, receive: Receiver<Progress>, count: usize) -> Res<Vec<Sample>> {
        let poll = Duration::from_secs_f64(crate::tunables::get().poll_seconds);
        let mut rows = vec![Sample::default(); count];
        let mut pending = count;
        let mut ready = 0;
        while pending > 0 {
            match receive.recv_timeout(poll) {
                Ok(Progress::GrammarReady) => {
                    ready += 1;
                    if ready == count {
                        self.start_pro_stream()?;
                    }
                }
                Ok(Progress::Finished(index, result)) => {
                    rows[index] = (*result)?;
                    pending -= 1;
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Fail::unexpected("RuntimeError", "a missing pro branch"))
                }
            }
            self.idle()?;
        }
        Ok(rows)
    }
}
