//! --tool-call-retry: when a reply is one malformed call, run its answer once more with a grammar that forces a call.
use super::*;
use crate::response::Conclusion;
use crate::structured::retry::{forced_call, GLM};

/// The fewest tokens that a retry gets. A short call needs about this many, so a smaller room gives another cut call.
pub const RETRY_ROOM_FLOOR: i64 = 64;

impl Handler<'_> {
    /// Replace a malformed call with the calls of one constrained job. event and end: the finished reply, which did not
    /// go out. None keeps that reply: no retry ran, or its output is not a clean call.
    ///
    /// The retry is a new job, not an append to a held slot (sched/append.rs). An append only adds tokens after the
    /// tokens of the slot, and the retry removes the malformed call. The malformed call is also known only after the
    /// model ended its turn, when the slot is already free: a hold there would keep each good reply's slot too.
    pub(super) fn retry_tool_call(
        &mut self,
        request: &Request,
        prompt_ids: &[i64],
        options: &Dict,
        event: &Dict,
        end: &Conclusion,
    ) -> Res<Option<(Dict, Conclusion)>> {
        // At the token limit the call is cut, and no room is left for another one. The loop guard leaves room.
        let ended = event.get("finish_reason").and_then(Value::as_str) == Some("stop") || self.out().looped;
        if request.ignore_eos || !ended || !self.out().only_a_failed_call(end) {
            return Ok(None);
        }
        let service = self.service;
        // This read sends nothing, so an error cannot be a lost client. The first reply still goes out.
        let Some(kept) = self.with_output(|o, w, s| o.kept_ids(w, s, prompt_ids)).unwrap_or(None) else {
            return Ok(None);
        };
        if request.max_tokens - (kept.len() as i64) < RETRY_ROOM_FLOOR {
            return Ok(None);
        }
        let form = service.call_form().or(service.tokenizer.flag("glm5next").then_some(GLM));
        let Some(grammar) = forced_call(&request.tools, &request.tool_choice, request.parallel_tool_calls, form) else {
            return Ok(None);
        };
        let jobs = self.wire.jobs.len();
        let mut tokens = vec![];
        let done = match self.run_retry(request, prompt_ids, &kept, grammar, options, &mut tokens) {
            Ok(done) => done,
            Err(Fail::Gone(kind)) => return Err(Fail::Gone(kind)),
            // The first reply is complete. An engine that refuses the retry must not change it to an error.
            Err(_) => None,
        };
        let (rescued, generated) = (done.is_some(), self.out().ids.len());
        // kept can have an end token that the server added. It is not a token of the model.
        let own = self.out().answer_from;
        let discarded = if rescued { generated.saturating_sub(own) } else { tokens.len() } as i64;
        service.emit(&metrics::tool_call_retry_line(
            &self.wire.request_id(),
            request.stream,
            self.out().invalid(),
            rescued,
            discarded,
        ));
        let Some(done) = done else {
            for job in self.wire.jobs.drain(jobs..) {
                job.cancel();
            }
            self.output.as_mut().expect("an output").retried = Some(discarded);
            return Ok(None);
        };
        let mut next = CompletionResponse::resumed(service, request, prompt_ids, &mut self.wire, &kept)?;
        next.take_over(self.output.take().expect("an output"));
        next.retried = Some(discarded);
        self.output = Some(next);
        for (token, time) in tokens {
            self.with_output(|o, w, s| o.token(w, s, token, time))?;
        }
        let end = self.with_output(|o, _, s| o.conclude(s, &done))?;
        Ok(Some((done, end)))
    }

    /// One job after the kept thought. Its tokens stay here, and a reply that sends nothing reads them: the stream can
    /// start only when each call is complete and valid. None: the output is no clean call, or it is a loop too.
    fn run_retry(
        &mut self,
        request: &Request,
        prompt_ids: &[i64],
        kept: &[i64],
        grammar: Value,
        options: &Dict,
        tokens: &mut Vec<(i64, Value)>,
    ) -> Res<Option<Dict>> {
        let ids = concat(prompt_ids, kept);
        let mut follow = continuation_request(request, request.max_tokens - kept.len() as i64, prompt_ids, None);
        follow.in_thinking = Some(false);
        // The thought is part of the prompt here, so the grammar replays no output (no constraint_from).
        follow.constraint = Some(grammar);
        let mut opts = options.clone();
        opts.shift_remove("thinking_dry");
        let service = self.service;
        let mut probe = CompletionResponse::quiet(service, request, prompt_ids, &mut self.wire, kept)?;
        let mut guard = self.tool_loop_guard(request);
        let job = service.backend.submit(&ids, &follow, &opts)?;
        self.push_job(job.clone());
        loop {
            let event = self.wait_event(&job, tokens.is_empty())?;
            let count = kept.len() + tokens.len();
            let Some(token) = service.validate_event(&event, count, ids.len(), request, kept.len())? else {
                let end = probe.conclude(service, &event)?;
                return Ok((end.called() && !probe.fell_back()).then_some(event));
            };
            tokens.push((token, event.get("crucible_t").cloned().unwrap_or(Value::Null)));
            probe.token(&mut self.wire, service, token, Value::Null)?;
            let stop = !request.ignore_eos && service.tokenizer.is_stop(token)?;
            let found = guard.as_mut().filter(|_| !stop).and_then(|guard| guard.observe(probe.held_call(), token));
            if let Some(found) = found {
                let id = self.wire.request_id();
                service.emit(&metrics::tool_loop_guard_line(&id, request.stream, count + 1, found, true));
                return Ok(None);
            }
        }
    }
}
