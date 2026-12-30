//! Engine command wire execution, interleaved decode pass handling, rejection handling, and prefill credit.
use super::{as_id, id_value, is_true, key_error, protocol, sorted, str_of, Batch, STEP_OPS};
use crate::sched::backend::error_event;
use crate::sched::constraint;
use crate::sched::engine_messages::{ENGINE_REJECTED, IMAGE_FAILED};
use crate::sched::error::{SchedError, SchedResult};
use crate::sched::job::SchedJob;
use crate::sched::lines::{self, int_of};
use crate::sched::payload::Prompt;
use crucible_chat::value::py_eq;
use crucible_chat::{Dict, Value};
use indexmap::{IndexMap, IndexSet};

#[derive(Default)]
struct CommandAccum {
    events: Vec<Value>,
    tokens: IndexMap<u64, Vec<i64>>,
    finished: IndexSet<u64>,
    dead: IndexSet<u64>,
    paused: IndexSet<u64>,
    pool_limited: IndexSet<u64>,
    paused_ever: IndexSet<u64>,
    held: IndexSet<u64>,
    part: Vec<Value>,
    part_tokens: IndexMap<u64, Vec<i64>>,
    part_finished: IndexSet<u64>,
    part_dead: IndexSet<u64>,
    part_paused: IndexSet<u64>,
    part_pool_limited: IndexSet<u64>,
    part_held: IndexSet<u64>,
    opened: bool,
    prefill_paused_in_part: bool,
    rejection: Option<Value>,
    passes: usize,
}

struct CommandCtx<'a> {
    op: &'a str,
    request_id: Option<u64>,
    selected: &'a [u64],
}

impl Batch {
    /// server/batch_backend.py: _copied_rows
    fn copied_rows(&mut self, id: u64, restored: Option<&Value>, cursor: bool) -> SchedResult<i64> {
        let entry = self.entry_mut(id)?;
        let rest = entry.effective_prompt_len() - entry.prefilled;
        match int_of(restored) {
            Some(r) if 0 < r && r <= rest && (cursor || r == rest) => {
                entry.set_prefilled(entry.prefilled + r);
                // A twin copy advances the cursor without computing rows. Attribute it to
                // this lease, never to the client's original prompt on a replay.
                if entry.original_request_id.is_some() {
                    entry.resumed_cached += r;
                } else {
                    let cached = int_of(entry.job.turn_get("opened_cached").as_ref()).unwrap_or(0);
                    entry.job.turn_set("opened_cached", Value::Int(cached + r));
                }
                Ok(r)
            }
            _ => protocol("The engine returned invalid restored rows."),
        }
    }

    /// server/batch_backend.py: _reported_rows
    fn reported_rows(&mut self, id: u64, cursor: Option<&Value>, emitted: bool) -> SchedResult<i64> {
        let entry = self.entry(id)?;
        match int_of(cursor) {
            // An exact cache hit can emit the first token from saved logits without computing a row.
            Some(c) if entry.restored && emitted && c == entry.prefilled && c == entry.effective_prompt_len() => {
                self.prefill_cursor = Some(c);
                Ok(0)
            }
            Some(c) if entry.prefilled < c && c <= entry.effective_prompt_len() => {
                let rows = c - entry.prefilled;
                self.prefill_cursor = Some(c);
                Ok(rows)
            }
            _ => protocol("The engine returned an invalid prefill cursor."),
        }
    }

    /// server/batch_backend.py: _command. Run one engine command and return its (start, end) server times. An
    /// interleaved prefill first returns verify passes for its decoders, each ended by a batch_part event.
    pub fn command(&mut self, payload: Dict, rows: Option<i64>) -> SchedResult<(f64, f64)> {
        self.run_command(payload, rows, None)
    }

    fn credit_pending_prefills(&mut self, op: &str, selected: &[u64], elapsed: f64, now: f64, rejected: bool) {
        let credit = if elapsed.is_finite() && elapsed > 0.0 { elapsed } else { 0.0 };
        match op {
            "prefill" | "prefill_batch" => {
                if !rejected {
                    for &id in selected {
                        if let Some(entry) = self.active.get_mut(&id) {
                            if !entry.ready && !entry.job.is_cancelled() {
                                entry.prefill_credit_s += credit;
                                entry.last_prefill_at = Some(now);
                                entry.credit_since_prefill_s = 0.0;
                            }
                        }
                    }
                }
                self.last_prefill_id = if op == "prefill" && !rejected && selected.len() == 1 {
                    let id = selected[0];
                    self.active.get(&id).is_some_and(|e| !e.ready && !e.job.is_cancelled()).then_some(id)
                } else {
                    None
                };
            }
            "open" => {
                // Opens (accepted KV restores or rejected validations) never credit waiting peers.
                // Only an accepted peer open clears last_prefill_id so rejected polls do not strip
                // decode credit from an actively progressing prompt.
                if !rejected {
                    for &id in selected {
                        if let Some(entry) = self.active.get_mut(&id) {
                            if !entry.ready && !entry.job.is_cancelled() {
                                entry.prefill_credit_s += credit;
                                if entry.last_prefill_at.is_some() {
                                    entry.credit_since_prefill_s += credit;
                                }
                            }
                        }
                    }
                    if self.last_prefill_id.is_some_and(|owner| !selected.contains(&owner)) {
                        self.last_prefill_id = None;
                    }
                }
            }
            _ => {
                // Non-prefill ops (decode steps, close) credit only the actively progressing prefill
                // owner so slow decode steps never push a progressing prompt overdue and never amplify
                // starvation for prompts stalled behind short follow-ups.
                if let Some(owner) = self.last_prefill_id {
                    if op == "close" && selected.contains(&owner) {
                        self.last_prefill_id = None;
                    } else if let Some(entry) = self.active.get_mut(&owner) {
                        if !entry.ready && !entry.job.is_cancelled() {
                            entry.prefill_credit_s += credit;
                            if entry.last_prefill_at.is_some() {
                                entry.credit_since_prefill_s += credit;
                            }
                        } else {
                            self.last_prefill_id = None;
                        }
                    } else {
                        self.last_prefill_id = None;
                    }
                }
            }
        }
    }

    fn send_command_wire(&self, payload: &Value, request_id: Option<u64>, open: Option<&Prompt>) -> SchedResult<()> {
        if let Some(prompt) = open {
            let id = request_id.expect("open has a request ID");
            let mut line = format!(r#"{{"op":"open","request_id":{id}"#);
            for key in ["fork_from", "fork_children"] {
                if let Some(value) = payload.get(key).and_then(|v| as_id(Some(v))) {
                    line.push_str(&format!(r#","{key}":{value}"#));
                }
            }
            line.push_str(r#","request":"#);
            line.push_str(prompt.line());
            line.push('}');
            self.link.send_owned(line)
        } else {
            self.send(payload)
        }
    }

    // A close has no timing summary. Count only commands that ran this lease, not time in the queue.
    fn charge_lease(&mut self, selected: &[u64], decode: bool, seconds: f64) {
        if self.kv_pool_op && seconds.is_finite() && seconds > 0.0 {
            for id in selected {
                if let Some(entry) = self.active.get_mut(id) {
                    entry.lease_seconds[usize::from(decode)] += seconds;
                }
            }
        }
    }

    fn flush_interleaved_part(
        &mut self,
        event: &Value,
        decoders: &mut Vec<u64>,
        request_id: Option<u64>,
        part_start: &mut f64,
        acc: &mut CommandAccum,
    ) -> SchedResult<()> {
        if decoders.is_empty() || !acc.events.is_empty() || str_of(event, "op") != Some("verify_step") {
            return protocol("The engine returned an unexpected decode pass boundary.");
        }
        self.check_complete(
            "verify_step",
            decoders,
            &acc.part_tokens,
            [&acc.part_finished, &acc.part_dead, &acc.part_paused, &acc.part_pool_limited, &acc.part_held],
        )?;
        let stepped = self.count_rounds(&acc.part_tokens, "verify_step", event.get("pass_rows"))?;
        self.charge_lease(decoders, true, self.now() - *part_start);
        self.publish(acc.part.drain(..), &acc.part_finished, &acc.part_dead)?;
        self.decode_lines(&stepped, &acc.part_finished, &acc.part_dead);
        let end = self.now();
        self.trace(*part_start, end, "verify_step", sorted(decoders.iter().copied()), None, None);
        self.finish_decode_round(acc.part_tokens.keys().copied());
        decoders.retain(|id| {
            ![&acc.part_finished, &acc.part_dead, &acc.part_paused, &acc.part_held]
                .iter()
                .any(|ended| ended.contains(id))
        });
        if request_id.is_some_and(|rid| acc.part_paused.contains(&rid)) {
            acc.prefill_paused_in_part = true;
        }
        acc.part_tokens.clear();
        acc.part_finished.clear();
        acc.part_dead.clear();
        acc.part_paused.clear();
        acc.part_pool_limited.clear();
        acc.part_held.clear();
        *part_start = end;
        acc.passes += 1;
        Ok(())
    }

    /// The ID in the log lines of an open request. The engine can know the request by another ID.
    pub(in crate::sched) fn logged_id(&self, id: u64) -> Value {
        id_value(self.active.get(&id).map_or(id, |entry| entry.shown_id(id)))
    }

    fn ingest_error_event(
        &mut self,
        event: Value,
        ctx: &CommandCtx<'_>,
        decoders: &[u64],
        id: Option<u64>,
        acc: &mut CommandAccum,
    ) -> SchedResult<()> {
        if Self::dead_end(&event, ctx.op) {
            // A grammar with no legal token ends only its own request; the peers of the command go on.
            let in_part = id.is_some_and(|id| decoders.contains(&id)) && acc.events.is_empty();
            let dead_id = if in_part {
                self.check_dead(&event, &acc.part_finished, decoders)?
            } else {
                self.check_dead(&event, &acc.finished, ctx.selected)?
            };
            let error = event.get("error").cloned();
            self.emit(&lines::engine_error_line_now(&self.logged_id(dead_id), ctx.op, error.as_ref(), true));
            if in_part {
                acc.part_dead.insert(dead_id);
                acc.part.push(event);
            } else {
                acc.dead.insert(dead_id);
                acc.events.push(event);
            }
            return Ok(());
        }
        let error = event.get("error");
        // A wait for a grammar or a kv_pool_busy FIFO wait is not an engine error: no log line.
        let text = error.and_then(Value::as_str);
        let waits = self.waits_for_grammar(ctx, text) || text.is_some_and(|e| e.starts_with("kv_pool_busy:"));
        if ctx.op != "open" || !waits {
            let request = match (ctx.request_id, ctx.selected) {
                (Some(id), _) => self.logged_id(id),
                (None, []) => Value::Null,
                (None, ids) => Value::List(ids.iter().map(|id| self.logged_id(*id)).collect()),
            };
            self.emit(&lines::engine_error_line_now(&request, ctx.op, error, is_true(event.get("recoverable"))));
        }
        // An open may be refused before it leases a slot; a prefill may end its own request when an image
        // file fails its check (before any decode pass of the command).
        let own = ctx.op == "prefill"
            && ctx.request_id.is_some()
            && as_id(event.get("request_id")) == ctx.request_id
            && acc.part.is_empty()
            && acc.passes == 0
            && match ctx.request_id.and_then(|r| self.active.get(&r)) {
                Some(entry) => event.get("slot_generation").is_some_and(|g| py_eq(g, &id_value(entry.generation))),
                None => return Err(key_error("batch_backend.py: _command own")),
            };
        if (ctx.op != "open" && !own)
            || !acc.events.is_empty()
            || !is_true(event.get("recoverable"))
            || !matches!(error, Some(Value::Str(_)))
        {
            return protocol("The engine rejected the batch command. Check its stderr log.");
        }
        acc.rejection = Some(event);
        Ok(())
    }

    fn ingest_command_event(
        &mut self,
        event: Value,
        ctx: &CommandCtx<'_>,
        decoders: &[u64],
        acc: &mut CommandAccum,
    ) -> SchedResult<()> {
        if acc.rejection.is_some() {
            return protocol("The engine returned output after a rejected open.");
        }
        let kind = str_of(&event, "event");
        let id = as_id(event.get("request_id"));
        if id.is_some_and(|id| {
            acc.dead.contains(&id)
                || acc.part_dead.contains(&id)
                || acc.paused.contains(&id)
                || acc.part_paused.contains(&id)
                || acc.paused_ever.contains(&id)
        }) {
            return protocol("The engine returned output after a dead end.");
        }
        if kind == Some("paused") && ["step", "spec_step", "verify_step", "prefill"].contains(&ctx.op) {
            // C1: During interleaved prefill, route any paused event before batch_part (including the
            // prefilling request_id or a third peer outside `decoders`) into `part` / `part_paused`.
            let in_part = ctx.op == "prefill" && !decoders.is_empty() && acc.events.is_empty();
            let paused_id = if in_part {
                self.check_paused(&event, &acc.part_finished)?
            } else {
                self.check_paused(&event, &acc.finished)?
            };
            acc.paused_ever.insert(paused_id);
            if in_part {
                acc.part_paused.insert(paused_id);
                acc.part.push(event);
            } else {
                acc.paused.insert(paused_id);
                acc.events.push(event);
            }
            return Ok(());
        }
        if kind == Some("held") {
            let in_part = id.is_some_and(|id| decoders.contains(&id)) && acc.events.is_empty();
            let (batch, seen, set, out) = if in_part {
                (decoders, &acc.part_tokens, &mut acc.part_held, &mut acc.part)
            } else {
                (ctx.selected, &acc.tokens, &mut acc.held, &mut acc.events)
            };
            if !set.insert(self.check_held(&event, batch, seen)?) {
                return protocol("The engine returned an invalid hold event.");
            }
            out.push(event);
            return Ok(());
        }
        if kind == Some("error") {
            return self.ingest_error_event(event, ctx, decoders, id, acc);
        }
        if id.is_some_and(|id| decoders.contains(&id)) && acc.events.is_empty() {
            self.validate_event(&event, "verify_step", decoders, &mut acc.part_tokens)?;
            if kind == Some("done") {
                let id = id.unwrap_or_default();
                if is_true(event.get("pool_limit")) {
                    acc.part_pool_limited.insert(id);
                }
                if !acc.part_finished.insert(id) {
                    return protocol("The engine returned duplicate completion events.");
                }
            }
            acc.part.push(event);
            return Ok(());
        }
        self.validate_event(&event, ctx.op, ctx.selected, &mut acc.tokens)?;
        if kind == Some("opened") {
            if acc.opened {
                return protocol("The engine returned duplicate lease events.");
            }
            acc.opened = true;
        }
        if kind == Some("done") {
            let did = id.unwrap_or_default();
            if is_true(event.get("pool_limit")) {
                acc.pool_limited.insert(did);
            }
            if !acc.finished.insert(did) {
                return protocol("The engine returned duplicate completion events.");
            }
        }
        acc.events.push(event);
        Ok(())
    }

    /// The engine refused an open because the grammar compiles, or because the compile queue is full. A new request gets
    /// the 503 of a full queue. A reply that already started waits, because its client has a part of the output. That is a
    /// paused job, a continuation, or a sibling: it opens after the first token of its leader (fork.rs). A job with an
    /// implicit grammar never waits for the queue: it opens without the grammar.
    fn waits_for_grammar(&self, ctx: &CommandCtx<'_>, error: Option<&str>) -> bool {
        if constraint::pending(error) {
            return true;
        }
        let queue_full = error.is_some_and(|e| e.split(':').next() == Some(constraint::BUSY_CODE));
        let continues = |job: &SchedJob| {
            job.after.is_some() || job.fork_of.is_some() || job.payload.fields.contains_key("constraint_from")
        };
        let entry = ctx.request_id.and_then(|id| self.active.get(&id));
        let implicit = entry.is_some_and(|entry| entry.job.has_implicit_constraint());
        queue_full && !implicit && (self.resuming_job.is_some() || entry.is_some_and(|entry| continues(&entry.job)))
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_command_rejection(
        &mut self,
        rejection: Value,
        ctx: &CommandCtx<'_>,
        rows: Option<i64>,
        start: f64,
        end: f64,
        in_flight_now: f64,
        engine_s: Option<f64>,
    ) -> SchedResult<(f64, f64)> {
        // Native validation promises no lease or device write; consume the boundary before recycling the slot.
        if let Some(fatal) = self.shared.fatal() {
            return Err(SchedError::Protocol(fatal));
        }
        self.trace(start, end, ctx.op, sorted(ctx.selected.iter().copied()), rows, engine_s);
        let mono_now = self.mono();
        let cmd_elapsed = (mono_now - in_flight_now).max(0.0);
        self.credit_pending_prefills(ctx.op, ctx.selected, cmd_elapsed, mono_now, true);
        let id = ctx.request_id.ok_or_else(|| key_error("batch_backend.py: payload request_id"))?;
        let error = rejection.get("error").and_then(Value::as_str);
        let opens_again = ctx.op == "open"
            && (self.waits_for_grammar(ctx, error)
                || constraint::refused(error)
                    && self.active.get(&id).is_some_and(|entry| entry.job.drop_implicit_constraint()));
        if opens_again {
            let entry = self.active.shift_remove(&id).ok_or_else(|| key_error("batch_backend.py: active.pop"))?;
            let resumed = self.resuming_job.take();
            self.compile_pending(id, entry, resumed)?;
            self.sync_count();
            return Ok((start, end));
        }
        if ctx.op == "open" && error.is_some_and(|e| e.starts_with("kv_pool_busy:")) {
            let entry = self.active.shift_remove(&id).ok_or_else(|| key_error("batch_backend.py: active.pop"))?;
            self.free_contexts.push(entry.slot_context);
            // The engine checks the grammar before the pool, so the compile wait is over.
            self.compile_waits.remove(&entry.job.key());
            if let Some(mut pj) = self.resuming_job.take() {
                pj.paused_epoch = self.completion_epoch;
                self.insert_paused(pj);
            } else {
                self.requeue(entry.job);
            }
            self.kv_pool_blocked = true;
            self.sync_count();
            return Ok((start, end));
        }
        self.resuming_job = None;
        let refused = if ctx.op == "open" { constraint::engine_refusal(error) } else { None };
        let status = constraint::refusal_status(error);
        let job = self.entry(id)?.job.clone();
        let reply = match refused {
            Some(text) => Value::Dict(crate::dict! {"event" => "error", "error" => text, "status" => status as i64}),
            None => error_event(if ctx.op == "prefill" { IMAGE_FAILED } else { ENGINE_REJECTED }),
        };
        self.deliver(&job, reply)?;
        self.release(id)?;
        Ok((start, end))
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_command(
        &mut self,
        ctx: &CommandCtx<'_>,
        mut rows: Option<i64>,
        boundary: Value,
        engine_s: Option<f64>,
        start: f64,
        end: f64,
        in_flight_now: f64,
        acc: CommandAccum,
    ) -> SchedResult<(f64, f64)> {
        if ctx.op == "open" && !acc.opened {
            return protocol("The engine omitted a sequence lease.");
        }
        let resumed = self.resuming_job.take();
        if let Some(entry) = ctx.request_id.filter(|_| ctx.op == "open").and_then(|id| self.active.get_mut(&id)) {
            if let Some(paused) = resumed {
                entry.tally = paused.tally;
                entry.inherit_drafts();
            }
            // A pause can make the job wait for its grammar again. That wait has its own clock.
            self.compile_waits.remove(&entry.job.key());
            if entry.job.payload.fields.contains_key("constraint") && !entry.job.constraint_dropped() {
                self.grammars_are_slow = false;
            }
        }
        self.check_complete(
            ctx.op,
            ctx.selected,
            &acc.tokens,
            [&acc.finished, &acc.dead, &acc.paused, &acc.pool_limited, &acc.held],
        )?;
        let stepped = if STEP_OPS.contains(&ctx.op) {
            self.count_rounds(&acc.tokens, ctx.op, boundary.get("pass_rows"))?
        } else {
            Vec::new()
        };
        if ctx.op == "close" && !acc.events.is_empty() {
            return protocol("The engine returned output after cancellation.");
        }
        let prefill_was_paused = ctx.op == "prefill"
            && (acc.prefill_paused_in_part || ctx.request_id.is_some_and(|rid| acc.paused.contains(&rid)));
        if ctx.op == "prefill" && !prefill_was_paused {
            let id = ctx.request_id.ok_or_else(|| key_error("batch_backend.py: payload request_id"))?;
            self.prefill_copied = if boundary.get("restored").is_some() {
                self.copied_rows(id, boundary.get("restored"), boundary.get("cursor").is_some())?
            } else {
                0
            };
            if boundary.get("cursor").is_some() {
                rows = Some(self.reported_rows(id, boundary.get("cursor"), acc.tokens.contains_key(&id))?);
            } else if self.prefill_copied != 0 || self.entry(id)?.vision_slices != 0 {
                rows = Some(0);
            }
        }
        self.trace(start, end, ctx.op, sorted(ctx.selected.iter().copied()), rows, engine_s);
        if ctx.op == "prefill" && !prefill_was_paused {
            let id = ctx.request_id.unwrap_or_default();
            let job = self.entry(id)?.job.clone();
            job.with_turn(|turn| {
                lines::add_chunk(turn, start, end, rows);
                if !acc.tokens.is_empty() && turn.get("t_prefill_end").is_none_or(Value::is_null) {
                    turn.insert("t_prefill_end".into(), Value::Float(end));
                }
            });
        } else if ctx.op == "prefill_batch" {
            for &id in ctx.selected {
                let (job, req_rows) = {
                    let entry = self.entry(id)?;
                    (entry.job.clone(), (entry.effective_prompt_len() - entry.prefilled).max(0))
                };
                job.with_turn(|turn| {
                    lines::add_chunk(turn, start, end, Some(req_rows));
                    if acc.tokens.contains_key(&id) && turn.get("t_prefill_end").is_none_or(Value::is_null) {
                        turn.insert("t_prefill_end".into(), Value::Float(end));
                    }
                });
            }
        }
        self.publish(acc.events, &acc.finished, &acc.dead)?;
        let mono_now = self.mono();
        self.credit_pending_prefills(ctx.op, ctx.selected, (mono_now - in_flight_now).max(0.0), mono_now, false);
        self.decode_lines(&stepped, &acc.finished, &acc.dead);
        Ok((start, end))
    }

    pub(super) fn run_command(
        &mut self,
        payload: Dict,
        rows: Option<i64>,
        open: Option<&Prompt>,
    ) -> SchedResult<(f64, f64)> {
        if let Some(stub) = self.command_stub.as_mut() {
            let op = payload.get("op").and_then(Value::as_str).unwrap_or_default().to_string();
            let selected: Vec<u64> = if op == "step" || op == "verify_step" || op == "prefill_batch" {
                payload
                    .get("request_ids")
                    .and_then(Value::as_list)
                    .map(|l| l.iter().filter_map(|v| as_id(Some(v))).collect())
                    .unwrap_or_default()
            } else {
                as_id(payload.get("request_id")).into_iter().collect()
            };
            let (start, end) = stub(&payload, rows);
            let now = self.mono();
            self.credit_pending_prefills(&op, &selected, (end - start).max(0.0), now, false);
            return Ok((start, end));
        }
        let payload = Value::Dict(payload);
        let op = payload.get("op").and_then(Value::as_str).unwrap_or_default();
        let list = |key: &str| -> Vec<u64> {
            payload
                .get(key)
                .and_then(Value::as_list)
                .map(|l| l.iter().filter_map(|v| as_id(Some(v))).collect())
                .unwrap_or_default()
        };
        let request_id = as_id(payload.get("request_id"));
        let selected: Vec<u64> = if op == "step" || op == "verify_step" || op == "prefill_batch" {
            list("request_ids")
        } else {
            request_id.into_iter().collect()
        };
        let mut decoders: Vec<u64> = if op == "prefill" { list("request_ids") } else { vec![] };
        let start = self.now();
        let in_flight_now = self.mono();
        let _in_flight_guard =
            self.note_in_flight(op, in_flight_now, |id| selected.contains(&id) || decoders.contains(&id));
        self.send_command_wire(&payload, request_id, open)?;
        let ctx = CommandCtx { op, request_id, selected: &selected };
        let mut acc = CommandAccum::default();
        let mut part_start = start;
        let (boundary, engine_s) = loop {
            let event = self.next()?;
            if !matches!(event, Value::Dict(_)) {
                return protocol("The engine returned a non-object batch event.");
            }
            match str_of(&event, "event") {
                Some("batch_end") => {
                    if str_of(&event, "op") != Some(op) {
                        return protocol("The engine returned the wrong batch boundary.");
                    }
                    if !acc.part.is_empty() {
                        return protocol("The engine left a decode pass without its boundary.");
                    }
                    let engine_s = match event.get("engine_s") {
                        Some(Value::Float(f)) => Some(*f),
                        _ => None,
                    };
                    break (event, engine_s);
                }
                Some("batch_part") => {
                    self.flush_interleaved_part(&event, &mut decoders, request_id, &mut part_start, &mut acc)?;
                }
                _ => self.ingest_command_event(event, &ctx, &decoders, &mut acc)?,
            }
        };
        let end = self.now();
        if let Some(rejection) = acc.rejection {
            return self.handle_command_rejection(rejection, &ctx, rows, start, end, in_flight_now, engine_s);
        }
        let decode = STEP_OPS.contains(&op);
        if decode || matches!(op, "prefill" | "prefill_batch") {
            let seconds = if acc.passes > 0 { end - part_start } else { engine_s.unwrap_or(end - start) };
            self.charge_lease(&selected, decode, seconds);
        }
        self.finalize_command(&ctx, rows, boundary, engine_s, start, end, in_flight_now, acc)
    }
}
