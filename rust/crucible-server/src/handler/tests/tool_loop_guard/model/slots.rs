//! The same ITF schedule drives real admission, publication and close. Content between lease changes is opaque here.
use super::*;
use crate::sched::backend::SubmitOptions;
use crate::sched::batch_backend::batch_submit;
use crate::sched::constraint::DEAD_END_TEXT;
use crate::sched::job::SchedJob;
use crate::sched::testkit::{request, scripted, Scripted};

const CONTEXT: i64 = 128;
const STOP: i64 = 2;

fn worker() -> Scripted {
    let mut s = scripted();
    {
        let mut config = s.batch.shared.config_mut();
        config.context = CONTEXT;
        config.constraint_ready = true;
        config.stop_ids = vec![STOP];
    }
    s.batch.slot_lru.configure_slots(&[CONTEXT], 0.0);
    s.batch.free_contexts = vec![CONTEXT];
    s.batch.expected_contexts = vec![CONTEXT];
    s.batch.streams = 1;
    s
}

fn submit(s: &Scripted, mode: &str) -> Arc<SchedJob> {
    let mut r = request(9);
    let mut grammar = dict! {"kind" => "structural_tag", "spec" => "{}"};
    if matches!(mode, "implicit" | "pool") {
        grammar.insert("implicit".into(), Value::Int(1));
    }
    r.constraint = Some(Value::Dict(grammar));
    batch_submit(&s.batch.shared, &[7, 8], &r, &SubmitOptions::new()).unwrap()
}

fn admit(s: &mut Scripted, step: &Step<'_>) {
    // sched/link.rs:442-455. The scripted link replies during send. The batch consumes events up to batch_end.
    s.link.respond(|cmd| {
        let id = int(cmd, "request_id").unwrap();
        let opened = dict! {"event" => "opened", "request_id" => id, "slot_generation" => id,
        "slot_context" => CONTEXT, "cached_tokens" => 0i64};
        vec![Value::Dict(opened), json(r#"{"event":"batch_end","op":"open"}"#)]
    });
    assert!(s.batch.admit().unwrap());
    let commands = s.link.commands();
    let r = commands.last().unwrap().get("request").unwrap();
    let bare = step.action() == "resume";
    assert_eq!(r.get("constraint").is_none(), bare);
    let kept = if bare { step.number("prefix") } else { 0 };
    let ids = r.get("ids").unwrap().as_list().unwrap();
    let actual: Vec<_> = ids.iter().map(|v| crate::pyval::as_int(Some(v)).unwrap()).collect();
    assert_eq!(actual, [7, 8, 9, 10][..2 + kept]);
    assert_eq!(int(r, "max_tokens"), Some(9 - kept as i64));
    assert_eq!(s.batch.shared.pending_tokens(), 0);
}

fn produce(s: &mut Scripted, token: i64, failure: Option<&'static str>) {
    let (&key, entry) = s.batch.active.first().unwrap();
    let id = key as i64;
    let op = if entry.ready { "step" } else { "prefill" };
    let mut output = vec![];
    let mut event = dict! {"request_id" => id, "slot_generation" => id};
    if let Some(error) = failure {
        event.extend(dict! {"event" => "error", "recoverable" => true, "error" => error});
    } else {
        event.extend(dict! {"event" => "token", "id" => token});
    }
    output.push(Value::Dict(event));
    if token == STOP {
        output.push(Value::Dict(dict! {"event" => "done", "request_id" => id, "slot_generation" => id,
        "prompt_tokens" => entry.effective_prompt_len(), "completion_tokens" => entry.count + 1,
        "finish_reason" => "stop"}));
    }
    output.push(Value::Dict(dict! {"event" => "batch_end", "op" => op}));
    s.link.respond(move |_| std::mem::take(&mut output));
    let cmd = if op == "step" {
        dict! {"op" => op, "request_ids" => vec![Value::Int(id)]}
    } else {
        dict! {"op" => op, "request_id" => id}
    };
    s.batch.command(cmd, None).unwrap();
}

fn close(s: &mut Scripted) {
    s.link.respond(|cmd| {
        assert_eq!(cmd.get("op").unwrap().as_str(), Some("close"));
        vec![json(r#"{"event":"batch_end","op":"close"}"#)]
    });
    assert!(s.batch.cancelled().unwrap());
}

fn fault(s: &mut Scripted, job: &SchedJob, state: &Step<'_>) {
    let cause = if state.text("mode") == "pool" { "kv_pool_busy: full" } else { DEAD_END_TEXT };
    produce(s, 0, Some(cause));
    if state.yes("dropped") {
        assert!(job.events.get_nowait().is_none());
        assert_eq!(s.batch.paused.len(), 1);
    } else {
        assert_eq!(int(&job.events.get_nowait().unwrap(), "status"), Some(503));
        assert!(s.batch.paused.is_empty());
    }
}

fn cancel(job: &SchedJob, seen: &Seen) {
    assert!(seen.job.cancelled.load(Ordering::SeqCst) && !seen.job.done.load(Ordering::SeqCst));
    job.cancel_job();
}

pub(super) fn replay(steps: &[Step<'_>], seen: &[Seen]) {
    let mut s = worker();
    let end = steps.last().unwrap();
    let first = submit(&s, end.text("mode"));
    let mut retry = None;
    for (i, state) in steps.iter().enumerate() {
        match state.action() {
            "init" => continue,
            "open" | "control" | "resume" | "grant" => admit(&mut s, state),
            "prefixTokens" => {
                for id in [9, 10] {
                    produce(&mut s, id, None);
                    assert_eq!(int(&first.events.get_nowait().unwrap(), "id"), Some(id));
                }
            }
            "deadEnd" => fault(&mut s, &first, state),
            "cancelPaused" => {
                first.cancel_job();
                assert!(s.batch.sweep_cancelled());
            }
            "lastToken" if state.yes("closing") => cancel(&first, &seen[0]),
            "decide" if state.number("attempts") == 1 && end.text("second") != "refused" => {
                retry = Some(submit(&s, "explicit"));
            }
            "finish" => produce(&mut s, STOP, None),
            "probeEnd" => match state.pick("answer") {
                "loop" => cancel(retry.as_ref().unwrap(), &seen[1]),
                "error" => produce(&mut s, 0, Some(DEAD_END_TEXT)),
                _ => produce(&mut s, STOP, None),
            },
            "release" => close(&mut s),
            "priorCall" | "startCall" | "repeatPrefix" | "lastToken" | "decide" | "refuse" | "probeCall"
            | "deliver" => {}
            other => panic!("unexpected action {other}"),
        }
        let slot =
            s.batch.active.values().next().map_or(0, |entry| if Arc::ptr_eq(&entry.job, &first) { 1 } else { 2 });
        assert_eq!(slot, state.number("slot"), "step {i}");
        assert_eq!(s.batch.free_contexts.len(), usize::from(slot == 0), "step {i}");
        assert_eq!(s.batch.completion_epoch as usize, state.number("releases"));
        assert_eq!(s.link.ops().iter().filter(|op| *op == "open").count(), state.number("opens"));
        assert_eq!(s.batch.active.values().any(|e| e.job.is_cancelled()), state.yes("closing"));
    }
    // A witness can end just after HTTP delivery and before the worker sees the cancellation.
    if end.yes("closing") {
        close(&mut s);
    }
    assert!(s.batch.active.is_empty() && s.batch.paused.is_empty() && s.batch.waiting.is_empty());
    assert_eq!(s.batch.free_contexts, [CONTEXT]);
}
