//! Replays the traces of the model tests/formal/sched-fairness on the real Batch::schedule: the clients open and close their
//! queues, each engine command takes the time of the trace, and the choice and the clocks must be the ones of the model.
use super::*;
use std::io::{BufRead, BufReader};

/// One unit of time of the model (BOUND = 2 is decode_max), in seconds.
const UNIT: f64 = 0.125;
const BOUND: i64 = 2;
const PROMPT: u64 = 1;
const DECODERS: [u64; 2] = [2, 3];
const CAPACITY: usize = 512;
const GRID: i64 = 2048;
const FLOOR: i64 = 512;
/// The prompt is so long that CRUCIBLE_PREFILL_ADAPT makes its chunks smaller. The model decides when it ends.
const PROMPT_START: i64 = 400_000;
const PROMPT_ROWS: i64 = 900_000;

fn num(value: &Value) -> i64 {
    value.get("#bigint").and_then(Value::as_str).and_then(|n| n.parse().ok()).expect("a number")
}

fn pick(state: &Value, key: &str) -> i64 {
    num(state.get("mbt::nondetPicks").and_then(|p| p.get(key)).and_then(|p| p.get("value")).expect("a pick"))
}

fn ids_of(command: &Value) -> Vec<u64> {
    let ids = command.get("request_ids").and_then(Value::as_list).unwrap_or_default();
    ids.iter().filter_map(|id| as_id(Some(id))).collect()
}

struct Replay {
    s: Scripted,
    /// The time of the next command in units, and the prompt rows that the engine ran.
    engine: Arc<Mutex<(i64, i64)>>,
    at: String,
}

impl Replay {
    fn new() -> Replay {
        let mut s = scripted();
        s.clock.set(0.0);
        s.batch.shared.config_mut().model.arch = "nemochonk".into();
        s.batch.model_layers = 8;
        s.batch.prefill_rows = Some(GRID);
        s.batch.prefill_interleave = 8;
        s.batch.interleave_min_rows = 256;
        s.batch.prefill_adapt = FLOOR;
        s.batch.last_step = 0.0;
        for id in DECODERS {
            let mut entry = live(job_with(d(r#"{"ids":[1], "max_tokens":1000000, "spec":0}"#), CAPACITY));
            (entry.generation, entry.count, entry.last_step) = (id, 2, Some(0.0));
            (entry.ready, entry.stepped) = (true, true);
            s.batch.active.insert(id, entry);
        }
        let engine = Arc::new(Mutex::new((0, 0)));
        let (state, clock) = (engine.clone(), s.clock.clone());
        s.link.respond(move |command| {
            let mut engine = lock(&state);
            clock.advance(engine.0 as f64 * UNIT);
            let op = command.get("op").and_then(Value::as_str).expect("op");
            let mut events: Vec<Value> = ids_of(command).into_iter().map(|id| token(id, id, 6)).collect();
            if op == "prefill" {
                if !events.is_empty() {
                    events.push(v(r#"{"event": "batch_part", "op": "verify_step"}"#));
                }
                engine.1 += int_of(command.get("rows")).unwrap_or(GRID);
                // An older engine reports no cursor. The server then counts the rows that it asked for.
                events.push(match engine.0 % 2 {
                    0 => v(&format!(r#"{{"event": "batch_end", "op": "prefill", "cursor": {}}}"#, engine.1)),
                    _ => batch_end(op),
                });
            } else {
                events.push(batch_end(op));
            }
            events
        });
        Replay { s, engine, at: String::new() }
    }

    fn new_prompt(&mut self) {
        let mut entry = live(job_with(d(r#"{"ids":[1], "max_tokens":8, "spec":0}"#), CAPACITY));
        (entry.generation, entry.prefilled, entry.resumed_prompt_len) = (PROMPT, PROMPT_START, Some(PROMPT_ROWS));
        lock(&self.engine).1 = PROMPT_START;
        self.s.batch.active.insert(PROMPT, entry);
    }

    /// 0: no output room. 1: room for one decode round. 2: room for all passes of a chunk.
    fn set_room(&mut self, id: u64, room: i64) {
        let events = &self.s.batch.active[&id].job.events;
        let unread = [CAPACITY - 1, CAPACITY - 3, 0][room as usize];
        while events.qsize() > unread {
            events.get_nowait();
        }
        while events.qsize() < unread {
            assert!(events.put_nowait(v(r#"{"event": "token"}"#)).is_ok());
        }
    }

    fn turn(&mut self, state: &Value, model: &Value) {
        let rooms = [pick(state, "roomA"), pick(state, "roomB")];
        DECODERS.into_iter().zip(rooms).for_each(|(id, room)| self.set_room(id, room));
        lock(&self.engine).0 = pick(state, "dur");
        assert!(self.s.batch.schedule().expect("a command"), "{}: no command", self.at);
        let with = |least: i64| -> Vec<u64> {
            DECODERS.into_iter().zip(rooms).filter(|(_, room)| *room >= least).map(|(id, _)| id).collect()
        };
        let sent = v(lock(&self.s.link.sent).last().expect("a command"));
        let chunk = sent.get("op").and_then(Value::as_str) == Some("prefill");
        let want = model.get("did").and_then(Value::as_str) == Some("chunk");
        assert_eq!(chunk, want, "{}: a chunk or a round", self.at);
        assert_eq!(ids_of(&sent), with(if chunk { 2 } else { 1 }), "{}: the decoders of the command", self.at);
        let rows = int_of(sent.get("rows")).unwrap_or(GRID);
        assert!((FLOOR..=GRID).contains(&rows), "{}: a chunk of {rows} rows", self.at);
        assert_eq!(rows < GRID, chunk && !with(2).is_empty(), "{}: only a chunk with decoders is small", self.at);
    }

    fn check(&mut self, model: &Value) {
        let batch = &mut self.s.batch;
        if num(model.get("left").expect("left")) == 0 {
            batch.active.shift_remove(&PROMPT);
        }
        if let Some(prompt) = batch.active.get(&PROMPT) {
            assert_eq!(prompt.prefilled, lock(&self.engine).1, "{}: prompt rows", self.at);
        }
        let now = batch.mono();
        let units = |since: f64| (((now - since) / UNIT) as i64).min(BOUND);
        let ages = model.get("age").and_then(|m| m.get("#map")).and_then(Value::as_list).expect("ages");
        for pair in ages {
            let pair = pair.as_list().expect("a pair");
            let last = batch.active[&(num(&pair[0]) as u64)].last_step.expect("a decoder clock");
            assert_eq!(units(last), num(&pair[1]), "{}: the clock of {}", self.at, num(&pair[0]));
        }
        assert_eq!(units(batch.last_step), num(model.get("round").expect("round")), "{}: the last round", self.at);
        assert_eq!(batch.prompt_waited, model.get("owed").is_some_and(Value::truthy), "{}: the prompt waited", self.at);
    }
}

#[test]
fn the_scheduler_follows_the_fairness_model() {
    let traces = include_bytes!("../../../../../tests/formal/sched-fairness/traces.itf.jsonl.gz");
    let lines = BufReader::new(flate2::read::MultiGzDecoder::new(&traces[..])).lines();
    let (mut count, mut old_clocks) = (0, 0);
    for line in lines {
        let trace = v(&line.expect("a line"));
        let mut replay = Replay::new();
        for (index, state) in trace.get("states").and_then(Value::as_list).expect("states").iter().enumerate() {
            let action = state.get("mbt::actionTaken").and_then(Value::as_str).expect("an action");
            let model = state.get("s").expect("a state");
            replay.at = format!("trace {count} step {index} {action}");
            match action {
                "init" => {}
                "newPrompt" => replay.new_prompt(),
                "turn" => replay.turn(state, model),
                other => panic!("unknown action {other}"),
            }
            replay.check(model);
            // A2: a ready decoder with an old clock, and the prompt has the turn.
            let batch = &replay.s.batch;
            let old = |id: &u64| batch.active[id].last_step.is_some_and(|at| batch.mono() - at >= 0.25);
            old_clocks += usize::from(batch.prompt_waited && DECODERS.iter().any(old));
        }
        count += 1;
    }
    assert!(count >= 50 && old_clocks > 0, "{count} traces, {old_clocks} old clocks");
}
