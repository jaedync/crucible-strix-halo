//! CPU-only Muse regression cases. The four frame fixtures use real token IDs.
//! No checkpoint, GPU, server or network is required.
use super::backend::{build_job, EngineConfig, Shared, SubmitOptions};
use super::clock::SystemClock;
use super::job::SchedJob;
use super::lines::{self, CaptureSink};
use crate::request::Request;
use crucible_chat::muse_glimmer::{MuseGlimmerStreamParser, EOM_TOKEN_ID, EOT_TOKEN_ID, MESSAGE_TOKEN_ID};
use crucible_chat::{pyjson, Dict, Value};
use std::sync::Arc;

const SELF: &[i64] = &[328, 19669, 200023, 17755, 200007]; // " to=self<|message|>Plan<|eom|>"
const USER: &[i64] = &[200022, 140680, 328, 76976, 200023, 6304, 200008];
const COMMENTARY: &[i64] = &[200022, 140680, 328, 41, 13929, 811, 200023, 8615, 200007];
const WEATHER: &[i64] = &[
    200022, 140680, 328, 41, 32895, 200023, 40, 33255, 50337, 123688, 460, 40, 33255, 38, 68137, 1327, 508, 32895,
    1153, 40, 33255, 38, 16691, 1327, 508, 23496, 1110, 111078, 695, 33255, 38, 16691, 460, 695, 33255, 38, 68137, 460,
    695, 33255, 50337, 123688, 42, 200008,
];

fn piece(id: i64) -> &'static str {
    match id {
        38 => ":",
        40 => "<",
        41 => "=",
        42 => ">",
        262 => " a",
        328 => " to",
        341 => " and",
        453 => "ass",
        460 => ">\n",
        508 => "=\"",
        517 => " with",
        695 => "</",
        811 => "ary",
        1110 => "\">",
        1153 => "\">\n",
        1327 => " name",
        1936 => " long",
        3044 => " very",
        6304 => "OK",
        6996 => " city",
        8615 => "Next",
        13929 => "comment",
        16691 => "parameter",
        17755 => "Plan",
        19669 => "=self",
        20336 => "istant",
        23496 => "city",
        32895 => "weather",
        33255 => "atem",
        50337 => ":function",
        68137 => "invoke",
        76976 => "=user",
        91729 => " Basel",
        111078 => "Bern",
        123688 => "_calls",
        140680 => "assistant",
        200007 => "<|eom|>",
        200008 => "<|eot|>",
        200022 => "<|start|>",
        200023 => "<|message|>",
        200001 => "<|end_of_text|>",
        123 => "to=",
        124 => "bad\nname",
        125 => "é",
        126 => "x",
        _ => "",
    }
}

fn backend() -> (Shared, Arc<CaptureSink>) {
    let cfg = EngineConfig {
        markers: [EOM_TOKEN_ID, MESSAGE_TOKEN_ID, EOT_TOKEN_ID].map(i64::from),
        stop_ids: vec![200001, 200008],
        ..Default::default()
    };
    let sink = Arc::new(CaptureSink::default());
    let shared = Shared::new(cfg, Arc::new(SystemClock), sink.clone());
    shared.init_muse_accounting(&|id| piece(id).to_owned());
    (shared, sink)
}

fn classes(turn: &Dict) -> [i64; 3] {
    let fields = lines::load_fields(&[turn]);
    ["think_tokens", "answer_tokens", "tool_tokens"].map(|k| lines::int_of(fields.get(k)).unwrap_or(0))
}

fn measure(stream: &[i64], thinking: bool, reasoning: &str, content: &str, weather: bool) -> [i64; 3] {
    let (shared, sink) = backend();
    let mut req = Request::new("chat", "muse", 256, 0);
    req.enable_thinking = thinking;
    let options = SubmitOptions { log_turn: true, ..Default::default() };
    let job = build_job(&shared, &[200022, 140680], &req, &options).unwrap();
    let mut parser = MuseGlimmerStreamParser::new();
    for (i, &id) in stream.iter().enumerate() {
        assert!(!piece(id).is_empty());
        parser.feed_token(Some(id as u32), piece(id));
        push(&shared, &job, id, i + 1);
    }
    let api = parser.finish("stop");
    assert!(api.malformed.is_empty());
    assert_eq!(api.content, content);
    assert_eq!(api.reasoning_content, reasoning);
    assert_eq!(api.tool_calls.len(), usize::from(weather));
    if weather {
        let f = api.tool_calls[0].get("function").unwrap();
        assert_eq!(f.get("name").unwrap().as_str(), Some("weather"));
        let args = pyjson::loads(f.get("arguments").unwrap().as_str().unwrap()).unwrap();
        assert_eq!(args.get("city").unwrap().as_str(), Some("Bern"));
    }
    let counts = job.with_turn(|turn| classes(turn));
    finish(&shared, &sink, &job, stream.len(), counts);
    counts
}

fn check(stream: &[i64], thinking: bool, reasoning: &str, content: &str, weather: bool, expected: [i64; 3]) {
    let counts = measure(stream, thinking, reasoning, content, weather);
    // Every complete frame belongs to its recipient, including its delimiters.
    assert_eq!(counts, expected, "[thinking, answer, tool] for content {content:?}");
}

#[test]
fn normal_after_reasoning() {
    check(&[SELF, USER].concat(), true, "Plan", "OK", false, [5, 7, 0]);
}

#[test]
fn start_assistant_switches_recipients_without_eom() {
    // No intermediate terminators. Each new start belongs to the next frame.
    let stream = [&SELF[..4], &COMMENTARY[..8], &WEATHER[..43], USER].concat();
    check(&stream, true, "Plan", "NextOK", true, [4, 15, 43]);
}

#[test]
fn stray_start_stays_in_reasoning() {
    let stream = [&SELF[..4], &[200022, 6304, 200007], USER].concat();
    check(&stream, true, "Plan<|start|>OK", "OK", false, [7, 7, 0]);
    let literal = [&SELF[..4], &[200022, 200023, 6304, 200008]].concat();
    check(&literal, true, "Plan<|start|><|message|>OK", "", false, [8, 0, 0]);
}

#[test]
fn stray_start_stays_in_tool_payload() {
    // Literal text between the ATEM opener and the weather invocation.
    let stream = [&WEATHER[..11], &[200022, 6304], &WEATHER[11..]].concat();
    check(&stream, true, "", "", true, [0, 0, 46]);
}

#[test]
fn partial_start_belongs_to_the_body_until_assistant_matches() {
    let partial = [&SELF[..4], &[200022, 453]].concat();
    check(&partial, true, "Plan<|start|>ass", "", false, [6, 0, 0]);
    let complete = [&partial[..], &[20336], &USER[2..]].concat();
    check(&complete, true, "Plan", "OK", false, [4, 8, 0]);
    let call = [&partial[..], &[20336], &WEATHER[2..]].concat();
    check(&call, true, "Plan", "", true, [4, 0, 45]);
    let retry = [&partial[..], USER].concat();
    check(&retry, true, "Plan<|start|>ass", "OK", false, [6, 7, 0]);
}

#[test]
fn recipient_limit_matches_the_parser_in_bytes() {
    // The recipient alone counts toward the limit. Each é is two UTF-8 bytes.
    for (prefix, content_start) in [(&[123][..], 0), (&WEATHER[..4], 2)] {
        for bytes in [255, 256, 257] {
            let mut stream = prefix.to_vec();
            stream.extend(std::iter::repeat_n(125, 127));
            stream.extend(std::iter::repeat_n(126, bytes - 254));
            stream.extend_from_slice(&WEATHER[5..]);
            let n = stream.len() as i64;
            if bytes <= 256 {
                check(&stream, false, "", "", true, [0, 0, n]);
            } else {
                // Overlong headers become ordinary text, including the message marker.
                let text: String = stream[content_start..stream.len() - 1].iter().map(|&id| piece(id)).collect();
                check(&stream, false, "", &text, false, [0, n, 0]);
            }
        }
    }
}

#[test]
fn direct_user_with_thinking_on_or_off() {
    for thinking in [false, true] {
        check(&USER[2..], thinking, "", "OK", false, [0, 5, 0]);
    }
}

#[test]
fn commentary_is_visible() {
    check(&[SELF, COMMENTARY, USER].concat(), true, "Plan", "NextOK", false, [5, 16, 0]);
}

#[test]
fn self_after_commentary() {
    check(&[SELF, COMMENTARY, &USER[..2], SELF, USER].concat(), true, "PlanPlan", "NextOK", false, [12, 16, 0]);
}

#[test]
fn real_atem_call_after_commentary() {
    check(&[SELF, COMMENTARY, WEATHER].concat(), true, "Plan", "Next", true, [5, 9, 44]);
}

#[test]
fn reasoning_only() {
    check(SELF, true, "Plan", "", false, [5, 0, 0]);
}

#[test]
fn explicit_tool_without_prose() {
    check(&[SELF, WEATHER].concat(), true, "Plan", "", true, [5, 0, 44]);
}

#[test]
fn plain_text_is_not_a_header() {
    check(&[6304, 328, 19669, 200008], false, "", "OK to=self", false, [0, 4, 0]);
}

#[test]
fn eight_more_user_tokens_change_only_the_answer_count() {
    // Identical headers and terminators cancel, regardless of who owns them.
    let run = |body: &[i64], visible: &str| {
        let stream = [SELF, &USER[..5], body, &USER[6..]].concat();
        measure(&stream, true, "Plan", visible, false)
    };
    let short = run(&[111078], "Bern");
    let long =
        run(&[111078, 341, 91729, 517, 262, 3044, 1936, 6996, 1327], "Bern and Basel with a very long city name");
    let delta = [long[0] - short[0], long[1] - short[1], long[2] - short[2]];
    assert_eq!(delta, [0, 8, 0], "[thinking, answer, tool] short={short:?}, long={long:?}");
}

fn chat(shared: &Shared) -> Arc<SchedJob> {
    let req = Request::new("chat", "muse", 256, 0);
    build_job(shared, &[200022, 140680], &req, &SubmitOptions { log_turn: true, ..Default::default() }).unwrap()
}

fn push(shared: &Shared, job: &Arc<SchedJob>, id: i64, total: usize) -> [i64; 3] {
    shared.stamp(job, Value::Dict(crate::dict! {"event" => "token", "id" => id}));
    let counts = job.with_turn(|turn| {
        assert_eq!(lines::int_of(turn.get("decode_tokens")), Some(total as i64));
        classes(turn)
    });
    assert_eq!(counts.iter().sum::<i64>(), total as i64);
    assert!(counts.iter().all(|n| *n >= 0));
    counts
}

fn finish(shared: &Shared, sink: &CaptureSink, job: &Arc<SchedJob>, total: usize, expected: [i64; 3]) {
    shared.stamp(job, Value::Dict(crate::dict! {"event" => "done", "completion_tokens" => total as i64}));
    let counts = job.with_turn(|turn| classes(turn));
    assert_eq!(counts, expected);
    let line = sink.bodies("crucible_turn").pop().expect("missing turn");
    let logged = ["think_tokens", "answer_tokens", "tool_tokens"].map(|k| lines::int_of(line.get(k)).unwrap());
    assert_eq!(logged, expected);
    assert_eq!(Some(logged.iter().sum::<i64>()), lines::int_of(line.get("completion_tokens")));
}

#[test]
fn interleaved_headers_and_bodies_are_job_local() {
    let (shared, sink) = backend();
    let a = chat(&shared);
    let b = chat(&shared);
    let reply = [SELF, COMMENTARY, USER].concat();
    for (i, &id) in WEATHER.iter().enumerate() {
        if let Some(&token) = reply.get(i) {
            push(&shared, &a, token, i + 1);
        }
        push(&shared, &b, id, i + 1);
        if i + 1 == reply.len() {
            finish(&shared, &sink, &a, reply.len(), [5, 16, 0]);
        }
    }
    finish(&shared, &sink, &b, WEATHER.len(), [0, 0, 44]);
    assert_eq!(a.with_turn(|turn| classes(turn)), [5, 16, 0]);
}

#[test]
fn empty_frames_still_charge_headers_and_terminators() {
    let (shared, sink) = backend();
    let job = chat(&shared);
    let stream =
        [&SELF[..3], &[200007], &COMMENTARY[..7], &[200007], &WEATHER[..6], &[200007], &USER[..5], &[200008]].concat();
    for (i, &id) in stream.iter().enumerate() {
        push(&shared, &job, id, i + 1);
    }
    finish(&shared, &sink, &job, stream.len(), [4, 14, 7]);
}

#[test]
fn truncation_at_every_tool_boundary_keeps_the_total() {
    let (shared, sink) = backend();
    for end in 0..=WEATHER.len() {
        let job = chat(&shared);
        for (i, &id) in WEATHER[..end].iter().enumerate() {
            push(&shared, &job, id, i + 1);
        }
        // A header without the message delimiter is still plain content.
        let n = end as i64;
        finish(&shared, &sink, &job, end, if end < 6 { [0, n, 0] } else { [0, 0, n] });
    }
}

#[test]
fn bare_atem_opener_can_span_pieces() {
    let (shared, sink) = backend();
    let job = chat(&shared);
    for (i, &id) in WEATHER[6..].iter().enumerate() {
        push(&shared, &job, id, i + 1);
    }
    finish(&shared, &sink, &job, WEATHER.len() - 6, [0, 0, 38]);
}

#[test]
fn invalid_and_oversized_headers_fall_back_to_content() {
    let (shared, sink) = backend();
    for stream in [
        vec![123, 124, 200023, 6304, 200001],
        vec![123, 40, 200023, 6304, 200008],
        [vec![123], vec![41; 257], vec![200023, 6304, 200007]].concat(),
    ] {
        let job = chat(&shared);
        for (i, &id) in stream.iter().enumerate() {
            push(&shared, &job, id, i + 1);
        }
        finish(&shared, &sink, &job, stream.len(), [0, stream.len() as i64, 0]);
    }
}

#[test]
fn only_muse_markers_trigger_a_single_vocabulary_scan() {
    let other = Shared::new(EngineConfig::default(), Arc::new(SystemClock), Arc::new(CaptureSink::default()));
    other.init_muse_accounting(&|_| panic!("unexpected scan for a different marker set"));
    assert!(chat(&other).muse.is_none());

    let (shared, _) = backend();
    shared.init_muse_accounting(&|_| panic!("unexpected second scan"));
    assert!(chat(&shared).muse.is_some());
}

#[test]
fn raw_completions_keep_the_generic_marker_path() {
    let (shared, _) = backend();
    let req = Request::new("completion", "muse", 256, 0);
    let job = build_job(&shared, &[200022, 140680], &req, &SubmitOptions::default()).unwrap();
    assert!(job.muse.is_none());
}
