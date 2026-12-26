//! Hy4.1-flash uses Hy4's turn and tool tags, but its template has only two effort levels.
//! Reference: tencent/Hy4.1-flash@e08355106a4203e212bc512c809912a28d2509ff.
use crucible_chat::template::{ChatTemplate, RenderOptions};
use crucible_chat::thinking::ThinkSplitter;
use crucible_chat::tools::hy4::{THINK, THINK_END, TURN_END};
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_chat::{pyjson, Dict, Value};
use serde_json::json;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[test]
fn max_uses_the_highest_effort_allowed_by_the_checkpoint() {
    for (levels, maximum) in [("['no_think', 'high']", "high"), ("['no_think', 'high', 'max']", "max")] {
        let source = concat!(
            "{% if reasoning_effort not in LEVELS %}{{ raise_exception('bad effort') }}{% endif %}",
            "{{ reasoning_effort }}"
        )
        .replace("LEVELS", levels);
        let template = ChatTemplate::from_source_for_family(&source, "hy4", Dict::new()).unwrap();
        for (thinking, word, expected) in [
            (true, None, "high"),
            (true, Some("high"), "high"),
            (true, Some("xhigh"), maximum),
            (true, Some("max"), maximum),
            (false, Some("max"), "no_think"),
            (false, None, "no_think"),
        ] {
            let opts =
                RenderOptions { enable_thinking: thinking, effort_word: word.map(String::from), ..Default::default() };
            assert_eq!(template.render(&[], &opts).unwrap(), expected, "{levels} {word:?}");
        }
    }
}

const TOOLS: &str = r#"[
    {"type":"function","function":{"name":"find","strict":true,"parameters":{"type":"object","properties":{
        "query":{"type":"string"},"options":{"type":"object"}}}}},
    {"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}
]"#;
const HISTORY: &str = r#"[
    {"role":"system","content":"Keep it short."},
    {"role":"user","content":"Find 雪."},
    {"role":"assistant","content":"Checking.","reasoning_content":"Plan.","tool_calls":[
        {"id":"a","type":"function","function":{"name":"find","arguments":{"query":"雪\n","options":{"n":[1,true,null]}}}},
        {"id":"b","type":"function","function":{"name":"ping","arguments":{}}}
    ]},
    {"role":"tool","tool_call_id":"b","content":"OK"},
    {"role":"tool","tool_call_id":"a","content":"2 results"},
    {"role":"user","content":"What next?"}
]"#;
// The generated part of the history's first assistant turn, from Python Jinja2 in high mode.
const REPLY: &str = concat!(
    "Plan.</think:opensource>Checking.<tool_calls:opensource><tool_call:opensource>find",
    "<arg_key:opensource>query</arg_key:opensource><arg_value:opensource>雪\n</arg_value:opensource>",
    "<arg_key:opensource>options</arg_key:opensource><arg_value:opensource>{\"n\": [1, true, null]}",
    "</arg_value:opensource></tool_call:opensource><tool_call:opensource>ping</tool_call:opensource>",
    "</tool_calls:opensource>"
);

fn list(text: &str) -> Vec<Value> {
    pyjson::loads(text).unwrap().as_list().unwrap().to_vec()
}

fn output() -> ToolOutput {
    let request = ToolRequest {
        tools: list(TOOLS),
        tool_choice: Value::str("auto"),
        parallel_tool_calls: true,
        constraint: false,
    };
    ToolOutput::new(Flavor::Hy4, request, true, false).unwrap()
}

#[test]
fn the_hy41_assistant_turn_parses_with_the_hy4_stream_reader() {
    let mut out = output();
    let mut splitter = ThinkSplitter::new(true, THINK_END, None);
    for piece in REPLY.split_inclusive(|_| true) {
        let (_, answer) = splitter.feed(piece, None);
        out.feed(&answer).unwrap();
    }
    let (message, deltas, reason) = out.finish("stop").unwrap();
    assert_eq!(splitter.reasoning, "Plan.");
    assert_eq!(reason, "tool_calls");
    assert_eq!(message.get("content").unwrap().as_str(), Some("Checking."));
    let calls = message.get("tool_calls").unwrap().as_list().unwrap();
    let history = list(HISTORY);
    let original = history[2].get("tool_calls").unwrap().as_list().unwrap();
    assert_eq!(calls.len(), original.len());
    assert_eq!(deltas.len(), calls.len());
    for (call, source) in calls.iter().zip(original) {
        let function = call.get("function").unwrap();
        let expected = source.get("function").unwrap();
        assert_eq!(function.get("name").unwrap().as_str(), expected.get("name").unwrap().as_str());
        let args = function.get("arguments").unwrap().as_str().unwrap();
        assert_eq!(args, pyjson::dumps_compact(expected.get("arguments").unwrap()).unwrap());
    }
}

#[test]
fn broken_blocks_stay_text_without_partial_calls() {
    let (_, answer) = REPLY.split_once(THINK_END).unwrap();
    let (cut, _) = answer.split_once("ping").unwrap();
    let duplicate = answer.replace(">options<", ">query<");
    for (text, finish) in [(cut, "length"), (duplicate.as_str(), "stop")] {
        let mut out = output();
        out.feed(text).unwrap();
        assert!(out.take_deltas().is_empty());
        let (message, deltas, reason) = out.finish(finish).unwrap();
        assert!(deltas.is_empty());
        assert_eq!(reason, finish);
        assert!(message.get("tool_calls").is_none());
        assert_eq!(message.get("content").unwrap().as_str(), Some(text));
    }
}

/// The checkpoint's template stays outside the tree. Use the same Jinja settings as Transformers.
fn jinja(root: &Path, context: serde_json::Value) -> String {
    let script = r#"
import json, pathlib, sys
from jinja2.sandbox import ImmutableSandboxedEnvironment

def reject(message):
    raise ValueError(message)

env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = reject
env.filters['tojson'] = json.dumps
source = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')
sys.stdout.buffer.write(env.from_string(source).render(**json.load(sys.stdin)).encode('utf-8'))
"#;
    let mut child = Command::new("python3")
        .args(["-c", script])
        .arg(root.join("chat_template.jinja"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(context.to_string().as_bytes()).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap()
}

#[test]
#[ignore = "set CRUCIBLE_TEST_HY41_CHECKPOINT to a Hy4.1 directory and install Python Jinja2"]
fn checkpoint_prompts_match_python_jinja2() {
    let root = std::env::var("CRUCIBLE_TEST_HY41_CHECKPOINT").unwrap();
    let root = Path::new(&root);
    let template = ChatTemplate::load(root).unwrap();
    assert!(template.hy4);
    let user = r#"[{"role":"user","content":"Hi!"}]"#;
    for (messages, tools, thinking, word, preserve) in [
        (user, "[]", true, None, None),
        (user, "[]", false, None, None),
        (HISTORY, TOOLS, true, Some("high"), None),
        (HISTORY, TOOLS, false, Some("off"), Some(true)),
        (HISTORY, TOOLS, true, Some("max"), Some(false)),
    ] {
        let opts = RenderOptions {
            enable_thinking: thinking,
            effort_word: word.map(String::from),
            tools: list(tools),
            preserve_thinking: preserve,
            ..Default::default()
        };
        let mut context = json!({
            "messages": serde_json::from_str::<serde_json::Value>(messages).unwrap(),
            "tools": serde_json::from_str::<serde_json::Value>(tools).unwrap(),
            "add_generation_prompt": true,
            "reasoning_effort": if thinking { "high" } else { "no_think" },
        });
        if let Some(value) = preserve {
            context["preserved_thinking"] = value.into();
        }
        let expected = jinja(root, context);
        if word == Some("high") {
            assert!(expected.contains(&format!("{THINK}{REPLY}{TURN_END}")));
        }
        assert_eq!(template.render(&list(messages), &opts).unwrap(), expected, "{word:?}");
    }
}
