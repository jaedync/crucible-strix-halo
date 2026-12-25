//! CRUCIBLE_EXACT=1 turns off both stages of the thinking loop guard. The variable belongs to the process, so this file
//! has one test and its own binary.
mod e1_common;

use crucible_server::api::{validate_request, ValidateOptions};
use crucible_server::service::{Service, ServiceOptions, StderrLog};
use crucible_server::Value;
use e1_common::fakes::{FakeBackend, FakeTokenizer};
use std::sync::Arc;

#[test]
fn exact_mode_turns_the_loop_guard_off() {
    let service = Service::new(
        Arc::new(FakeBackend::new(Value::Int(4096))),
        Arc::new(FakeTokenizer::new(vec![1, 2])),
        ServiceOptions::default(),
        None,
        None,
        Arc::new(StderrLog),
    );
    let body = crucible_chat::pyjson::loads(
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2048,"enable_thinking":true}"#,
    )
    .unwrap();
    let request = validate_request(&body, "chat", &ValidateOptions::new("crucible")).unwrap();
    for (value, active) in [(None, true), (Some("0"), true), (Some("1"), false), (Some(" 1 "), false)] {
        match value {
            Some(value) => std::env::set_var("CRUCIBLE_EXACT", value),
            None => std::env::remove_var("CRUCIBLE_EXACT"),
        }
        assert_eq!(service.thinking_loop_guard_active(&request), active, "{value:?}");
    }
}
