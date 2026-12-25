//! Pins the request plan of each tokenizer family flag: call form, output room, YaRN reserve and thinking rules.
//! The rows come from the Service before the family policy table (980af4f).
mod e1_common;
use crucible_server::request::Request;
use crucible_server::service::{Service, ServiceOptions};
use crucible_server::Value;
use e1_common::fakes::*;
use e1_common::*;

fn family_service(flag: &'static str, context: i64, rope_reserve: Option<i64>) -> Service {
    let mut tokenizer = FakeTokenizer::new(vec![1, 2, 3]);
    tokenizer.has = vec!["think_close_ids", "think_end_id"];
    if !flag.is_empty() {
        tokenizer.flags = vec![flag];
    }
    let options = ServiceOptions {
        rope_reserve,
        clamp_max_tokens: true,
        min_thinking_tokens: 32,
        ..ServiceOptions::default()
    };
    service(FakeBackend::new(Value::Int(context)), tokenizer, options).0
}

fn chat(thinking: bool, max_tokens: i64) -> Request {
    let mut request = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &opts("crucible")).unwrap();
    request.enable_thinking = thinking;
    request.max_tokens = max_tokens;
    request
}

/// The output room without and with a YaRN reserve, for all room and for a fixed count.
fn fit_row(flag: &'static str) -> String {
    let mut out = vec![];
    for rope_reserve in [None, Some(1000)] {
        for (context, prompt) in [(100, 90), (600_000, 90), (1_100_000, 90), (1_100_000, 300_000)] {
            let service = family_service(flag, context, rope_reserve);
            for all in [true, false] {
                let mut request = chat(true, 700_000);
                request.max_tokens_all = all;
                let fitted = service.fit(&request, prompt).unwrap();
                let rope = fitted.rope_mode.as_deref().unwrap_or("-").to_string();
                out.push(format!("{}/{}/{rope}", fitted.max_tokens, fitted.rope_clamped_from));
            }
        }
    }
    out.join(" ")
}

/// The thinking rules for short and long replies, with thinking on and off.
fn thinking_row(flag: &'static str) -> String {
    let service = family_service(flag, 10_000, None);
    let mut out = vec![];
    for (thinking, max_tokens) in [(true, 2), (true, 20), (true, 2000), (false, 2), (false, 2000)] {
        let request = chat(thinking, max_tokens);
        let (planned, ids, _) = service.plan(&request).unwrap();
        out.push(format!(
            "{} {} {:?} | {:?} {} {:?} {}",
            service.skips_thinking(&request),
            service.thinking_loop_guard_active(&request),
            service.think_cap(&request).map(|cap| cap.tokens),
            planned.in_thinking,
            planned.enable_thinking,
            planned.thinking_skipped_by,
            ids.len(),
        ));
    }
    out.join("; ")
}

const ROOM_0: &str = concat!(
    "11/0/- 11/0/- 262055/0/- 599911/0/- 262055/0/- 700000/0/- 800001/0/- 700000/0/- ",
    "11/0/plain 11/0/plain 262055/599911/plain 262055/599911/plain 262055/1099911/plain 262055/700000/plain 800001/0/- 700000/0/-"
);
const ROOM_1: &str = concat!(
    "11/0/- 11/0/- 599911/0/- 599911/0/- 1048487/0/- 700000/0/- 748577/0/- 700000/0/- ",
    "11/0/plain 11/0/plain 262055/599911/plain 262055/599911/plain 262055/1099911/plain 262055/700000/plain 800001/0/- 700000/0/-"
);
const ROOM_2: &str = concat!(
    "11/0/- 11/0/- 599911/0/- 599911/0/- 1099911/0/- 700000/0/- 800001/0/- 700000/0/- ",
    "11/0/- 11/0/- 599911/0/- 599911/0/- 1099911/0/- 700000/0/- 800001/0/- 700000/0/-"
);
const ROOM_3: &str = concat!(
    "11/0/- 11/0/- 599911/0/- 599911/0/- 1048487/0/- 700000/0/- 748577/0/- 700000/0/- ",
    "11/0/- 11/0/- 599911/0/- 599911/0/- 1048487/0/- 700000/0/- 748577/0/- 700000/0/-"
);
const THINKING_0: &str = concat!(
    "true true Some(1) | None false Some(\"min_thinking_tokens\") 3; ",
    "true true Some(15) | None false Some(\"min_thinking_tokens\") 3; ",
    "false true Some(1500) | None true None 3; ",
    "false false None | None false None 3; ",
    "false false None | None false None 3"
);
const THINKING_1: &str = concat!(
    "false true Some(1) | Some(false) true None 3; ",
    "false true Some(15) | None true None 3; ",
    "false true Some(1500) | None true None 3; ",
    "false true Some(1) | Some(false) false None 3; ",
    "false true Some(1500) | None false None 3"
);
const THINKING_2: &str = concat!(
    "false true Some(1) | None true None 3; ",
    "false true Some(15) | None true None 3; ",
    "false true Some(1500) | None true None 3; ",
    "false true Some(1) | None false None 3; ",
    "false true Some(1500) | None false None 3"
);

/// (flag, output room, call form, thinking rules).
const GOLDEN: [(&str, &str, &str, &str); 9] = [
    ("", ROOM_0, "None", THINKING_0),
    ("flashnext", ROOM_0, "None", THINKING_0),
    ("qwen4", ROOM_1, "None", THINKING_0),
    ("hy4", ROOM_0, "Some(\"hy4\")", THINKING_0),
    ("glm5next", ROOM_2, "None", THINKING_1),
    ("deepseekv41", ROOM_3, "Some(\"deepseekv41\")", THINKING_0),
    ("nemochonk", ROOM_2, "Some(\"nemochonk\")", THINKING_2),
    ("inkling2", ROOM_0, "None", THINKING_0),
    ("muse_glimmer", ROOM_0, "None", THINKING_0),
];

#[test]
fn every_family_flag_keeps_its_request_plan() {
    let mut changed = String::new();
    for (flag, room, call_form, thinking) in GOLDEN {
        let form = format!("{:?}", family_service(flag, 100, None).call_form());
        let rows = (fit_row(flag), form, thinking_row(flag));
        if (room, call_form, thinking) != (&rows.0, &rows.1, &rows.2) {
            changed += &format!("{flag}:\n  {:?}\n  {:?}\n  {:?}\n", rows.0, rows.1, rows.2);
        }
    }
    assert!(changed.is_empty(), "changed request plans:\n{changed}");
}
