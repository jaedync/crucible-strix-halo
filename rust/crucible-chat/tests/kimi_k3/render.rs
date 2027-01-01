use super::*;

fn plain() -> ToolRequest {
    ToolRequest { tools: vec![], ..policy() }
}
fn show(ids: &[u32]) -> String {
    String::from_utf8(TK.decode_bytes(ids).unwrap()).unwrap()
}
#[test]
fn exact_segments_without_bos_or_injected_controls() {
    let msg = v(r#"{"role":"user","content":"<|open|>ab"}"#);
    let prompt =
        render(&TK, &[msg], &plain(), Options { reasoning_effort: Some("none"), ..Default::default() }).unwrap();
    let mut ids = vec![O, 318];
    ids.extend(b" role".map(u32::from));
    ids.push(311);
    ids.extend(b"user\"".map(u32::from));
    ids.push(S);
    ids.extend(b"<|open|>".map(u32::from));
    ids.extend([309, C, 318, S, E, O, 318]);
    ids.extend(b" role".map(u32::from));
    ids.push(311);
    ids.extend(b"assistant\"".map(u32::from));
    ids.extend([S, O, 315, S]);
    assert_eq!(prompt.ids, ids);
    assert_eq!(prompt.initial_channel, Channel::Response);
    assert_eq!(prompt.stop_ids, [EOS, E]);
}
#[test]
fn efforts_and_order() {
    let msgs = v(
        r#"[{"role":"developer","content":"first"},{"role":"system","tools":[{"type":"function","function":{"name":"other"}}],"content":"second"},{"role":"assistant","content":"ok"}]"#,
    );
    let req = ToolRequest { tool_choice: Value::str("required"), ..policy() };
    let fmt = v(r#"{"type":"json_schema","json_schema":{"schema":{"type":"string"}}}"#);
    let prompt =
        render(&TK, msgs.as_list().unwrap(), &req, Options { response_format: Some(&fmt), ..Default::default() })
            .unwrap();
    assert_eq!(prompt.initial_channel, Channel::Think);
    let text = show(&prompt.ids);
    let mut rest = text.as_str();
    for part in [
        "tool-declare",
        "echo",
        "thinking-effort",
        "max",
        "role=\"system\"<|sep|>first",
        "tool-declare",
        "other",
        "second",
        "think<|sep|><|close|>think",
        "response<|sep|>ok",
        "tool-choice",
        "required",
        "response-format",
        r#"{"type":"string"}"#,
        "role=\"assistant\"<|sep|><|open|>think<|sep|>",
    ] {
        rest = rest.split_once(part).unwrap_or_else(|| panic!("{part} missing: {text}")).1;
    }
    assert!(rest.is_empty());
    let pro = Tokenizer::from_text(&ranks(), CONFIG, Profile { version: Version::K31Pro, ..spec() }).unwrap();
    for effort in ["low", "medium", "high", "max", "xhigh", "bad"] {
        let opts = Options { reasoning_effort: Some(effort), ..Default::default() };
        assert_eq!(render(&TK, &[], &plain(), opts).is_ok(), matches!(effort, "low" | "high" | "max"));
        assert_eq!(render(&pro, &[], &plain(), opts).is_ok(), matches!(effort, "low" | "medium" | "high" | "max"));
    }
    for opts in [
        Options { thinking: Some(true), enable_thinking: Some(false), ..Default::default() },
        Options { thinking: Some(false), reasoning_effort: Some("high"), ..Default::default() },
        Options { enable_thinking: Some(true), reasoning_effort: Some("none"), ..Default::default() },
    ] {
        assert!(render(&TK, &[], &plain(), opts).is_err());
    }
}
const HISTORY: &str = r#"[
{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"echo","arguments":{"a&\"":"!","yes":true}}},{"id":"b","type":"function","function":{"name":"echo","arguments":"{}"}}]},
{"role":"tool","tool_call_id":"b","content":[{"type":"image_url","image_url":{"url":"b"}},{"type":"text","text":"B<|media_pad|>"}]},
{"role":"tool","tool_call_id":"a","content":[{"type":"text","text":"A"},{"type":"image_url","image_url":{"url":"a"}}]}]"#;
#[test]
fn reverse_tool_results_keep_media_source_and_escaped_keys() {
    let msgs = v(HISTORY);
    let prompt = render(&TK, msgs.as_list().unwrap(), &policy(), Options::default()).unwrap();
    assert_eq!(
        prompt.media_order,
        [MediaSource { message_index: 2, part_index: 1 }, MediaSource { message_index: 1, part_index: 0 }]
    );
    assert_eq!(prompt.ids.iter().filter(|&&id| id == MEDIA).count(), 2);
    let text = show(&prompt.ids);
    assert!(text.contains(r#"call tool="echo" index="1""#));
    assert!(text.contains(r#"argument key="a&amp;&quot;" type="string"<|sep|>!"#));
    assert!(text.contains(r#"role="tool" tool="echo" index="1"<|sep|>A<|media_pad|>"#));
    assert!(text.find(">A<").unwrap() < text.find(">B<").unwrap());
    let unresolved = Tokenizer::from_text(&ranks(), CONFIG, Profile { media_id: None, ..spec() }).unwrap();
    assert!(render(&unresolved, msgs.as_list().unwrap(), &policy(), Options::default()).is_err());
}
#[test]
fn incomplete_tool_result_group_rejected() {
    let msgs = v(HISTORY);
    let group = &msgs.as_list().unwrap()[..2];
    assert!(render(&TK, group, &policy(), Options::default()).is_err());
}
#[test]
fn named_selection_is_visible_before_unconstrained_generation() {
    let mut req = policy();
    req.tools.push(v(r#"{"type":"function","function":{"name":"other"}}"#));
    let auto = render(&TK, &[], &req, Options::default()).unwrap();
    req.tool_choice = v(r#"{"type":"function","function":{"name":"other"}}"#);
    let named = render(&TK, &[], &req, Options::default()).unwrap();
    assert!(named.ids != auto.ids);
    let text = show(&named.ids);
    let choice = text.split_once("tool-choice").unwrap().1;
    assert!(choice.split_once("role=\"assistant\"").unwrap().0.contains("other"));
}
#[test]
fn reject_conflicting_names_and_reused_ids() {
    let msgs = v(HISTORY);
    let repeated = [msgs.as_list().unwrap(), msgs.as_list().unwrap()].concat();
    assert!(render(&TK, &repeated, &policy(), Options::default()).is_err());
    let conflict = v(&HISTORY.replace(r#""role":"tool""#, r#""role":"tool","name":"wrong""#));
    assert!(render(&TK, conflict.as_list().unwrap(), &policy(), Options::default()).is_err());
}
#[test]
fn invalid_history_rejected() {
    for bad in [
        HISTORY.replace(r#""id":"a""#, r#""id":"b""#),
        HISTORY.replace(r#""tool_call_id":"a""#, r#""tool_call_id":"x""#),
        HISTORY.replace(r#""tool_call_id":"b""#, r#""tool_call_id":"a""#),
        HISTORY.replace("{}", "[]"),
        HISTORY.replace("{}", r#"{\"k\":1,\"k\":2}"#),
    ] {
        assert!(render(&TK, v(&bad).as_list().unwrap(), &policy(), Options::default()).is_err());
    }
}
