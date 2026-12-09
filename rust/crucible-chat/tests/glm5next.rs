//! Integration tests for GLM-5.3-Flash (`glm5_next`) chat template rendering, reasoning effort mapping,
//! multimodal image marker handling, streaming `<think>` + `<tool_call>` parsing, and `Flavor::Glm5Next` `ToolOutput`.
use crucible_chat::glm5next::{
    self, Glm5NextStreamParser, BEGIN_OF_IMAGE, END_OF_IMAGE, EOS_TOKEN_IDS, IMAGE_PLACEHOLDER,
};
use crucible_chat::pyjson;
use crucible_chat::template::{ChatTemplate, RenderOptions};
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_chat::{Dict, Error, Value};

/// Full verbatim 210-line GLM-5.3-Flash `chat_template.jinja` (`turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw`).
const GLM5NEXT_TEMPLATE: &str = r#"[gMASK]<sop>
{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}
{%- if effective_reasoning_effort is not none -%}<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}{%- endif -%}
{%- if tools -%}
{%- macro tool_to_json(tool) -%}
    {%- set ns_tool = namespace(first=true) -%}
    {{ '{' -}}
    {%- for k, v in tool.items() -%}
        {%- if k != 'defer_loading' and k != 'strict' -%}
            {%- if not ns_tool.first -%}{{- ', ' -}}{%- endif -%}
            {%- set ns_tool.first = false -%}
            "{{ k }}": {{ v | tojson(ensure_ascii=False) }}
        {%- endif -%}
    {%- endfor -%}
    {{- '}' -}}
{%- endmacro -%}
{%- macro tool_references_to_response(refs) -%}
    {{- '<tool_response><tools>\n' -}}
    {%- for tr in refs -%}
        {%- for tool in tools -%}
            {%- if 'function' in tool -%}
                {%- set tool = tool['function'] -%}
            {%- endif -%}
            {%- if tool.name == tr.name -%}
                {{- tool_to_json(tool) + '\n' -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endfor -%}
    {{- '</tools></tool_response>' -}}
{%- endmacro -%}
<|system|>
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{% for tool in tools %}
{%- if 'function' in tool -%}
    {%- set tool = tool['function'] -%}
{%- endif -%}
{% if tool.defer_loading is not defined or not tool.defer_loading %}
{{ tool_to_json(tool) }}
{% endif %}
{% endfor %}
</tools>

For each function call, output the function name and arguments within the following XML format:
<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>{%- endif -%}
{%- macro visible_text(content) -%}
    {%- if content is string -%}
        {{- content }}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is mapping and item.type == 'text' -%}
                {{- item.text }}
            {%- elif item is string -%}
                {{- item }}
            {%- elif item is mapping and item.type in ['image', 'image_url', 'video', 'video_url', 'audio', 'audio_url', 'input_audio'] -%}
                {%- set media_type = item.type | replace('_url', '') | replace('input_', '') -%}
                {{- "<reminder>You are unable to process this " ~ media_type ~ " because you don't have multi-modal input ability. Try different methods.</reminder>" }}
            {%- endif -%}
        {%- endfor -%}
    {%- else -%}
        {{- content }}
    {%- endif -%}
{%- endmacro -%}
{%- macro tool_response(text) -%}
{{- '<tool_response>' + text + '</tool_response>' -}}
{%- endmacro -%}
{%- macro render_tool_response(m) -%}
{%- if m.content is string -%}
    {{- tool_response(m.content) -}}
{%- elif m.content and m.content is not mapping and m.content.0.type == "tool_reference" -%}
    {{- tool_references_to_response(m.content) -}}
{%- elif is_list_of_outputs(m) -%}
    {%- for tr in m.content -%}
        {%- if tr.output is iterable and tr.output is not string and tr.output is not mapping and tr.output and tr.output.0.type == "tool_reference" -%}
            {{- tool_references_to_response(tr.output) -}}
        {%- else -%}
            {{- tool_response(visible_text(tr.output)) -}}
        {%- endif -%}
    {%- endfor -%}
{%- else -%}
    {{- tool_response(visible_text(m.content)) -}}
{%- endif -%}
{%- endmacro -%}
{%- macro id_of(obj) -%}
    {%- if obj.tool_call_id -%}
        {{- obj.tool_call_id -}}
    {%- elif obj.id -%}
        {{- obj.id -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro is_list_of_outputs(m) -%}
    {%- if m.content and m.content.0.output is defined -%}1{%- endif -%}
{%- endmacro -%}
{%- set ns = namespace(last_user_index=-1) -%}
{%- for m in messages %}
    {%- if m.role == 'user' %}
        {%- set ns.last_user_index = loop.index0 -%}
    {%- endif %}
{%- endfor %}
{%- for m in messages -%}
{%- if m.role == 'user' -%}<|user|>{{ visible_text(m.content) }}
{%- elif m.role == 'assistant' -%}
<|assistant|>
{%- set content = visible_text(m.content) %}
{%- if m.reasoning_content is string %}
    {%- set reasoning_content = m.reasoning_content %}
{%- elif '</think>' in content %}
    {%- set reasoning_content = content.split('</think>')[0].split('<think>')[-1] %}
    {%- set content = content.split('</think>')[-1] %}
{%- endif %}
{%- if ((clear_thinking is defined and not clear_thinking) or loop.index0 > ns.last_user_index) and reasoning_content is defined -%}
{{ '<think>' + reasoning_content +  '</think>'}}
{%- else -%}
{{ '<think></think>' }}
{%- endif -%}
{%- if content.strip() -%}
{{ content.strip() }}
{%- endif -%}
{% if m.tool_calls %}
{% for tc in m.tool_calls %}
{%- if tc.function %}
    {%- set tc = tc.function %}
{%- endif %}
{{- '<tool_call>' + tc.name -}}
{% set _args = tc.arguments %}{% for k, v in _args.items() %}<arg_key>{{ k }}</arg_key><arg_value>{{ v | tojson(ensure_ascii=False) if v is not string else v }}</arg_value>{% endfor %}</tool_call>{% endfor %}
{% endif %}
{%- elif m.role == 'tool' -%}
{%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
    {{- '<|observation|>' -}}
    {%- set block_start = loop.index0 -%}
    {%- set ns_blk = namespace(end=block_start) -%}
    {%- for j in range(block_start, messages|length) -%}
        {%- if messages[j].role == 'tool' -%}
            {%- set ns_blk.end = j -%}
        {%- else -%}
            {%- break -%}
        {%- endif -%}
    {%- endfor -%}
    {%- set ns_a = namespace(tool_calls=none) -%}
    {%- if block_start > 0 and messages[block_start - 1].role == 'assistant' and messages[block_start - 1].tool_calls -%}
        {%- set ns_a.tool_calls = messages[block_start - 1].tool_calls -%}
    {%- endif -%}
    {%- set ns_chk = namespace(can_sort=true) -%}
    {%- if not ns_a.tool_calls -%}
        {%- set ns_chk.can_sort = false -%}
    {%- else -%}
        {%- for k in range(block_start, ns_blk.end + 1) -%}
            {%- set m = messages[k] -%}
            {%- if is_list_of_outputs(m) -%}
                {%- for entry in m.content -%}
                    {%- set eid = id_of(entry) -%}
                    {%- if not eid -%}
                        {%- set ns_chk.can_sort = false -%}
                    {%- endif -%}
                {%- endfor -%}
            {%- else -%}
                {%- set tk_id = id_of(m) -%}
                {%- if not tk_id -%}
                    {%- set ns_chk.can_sort = false -%}
                {%- endif -%}
            {%- endif -%}
        {%- endfor -%}
        {%- for tc in ns_a.tool_calls -%}
            {%- set tc_id = id_of(tc) -%}
            {%- if not tc_id -%}
                {%- set ns_chk.can_sort = false -%}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {%- if ns_chk.can_sort -%}
        {%- for tc in ns_a.tool_calls -%}
            {%- set tc_id = id_of(tc) -%}
            {%- for k in range(block_start, ns_blk.end + 1) -%}
                {%- set m = messages[k] -%}
                {%- if is_list_of_outputs(m) -%}
                    {%- for entry in m.content -%}
                        {%- set eid = id_of(entry) -%}
                        {%- if eid == tc_id -%}
                            {%- if entry.output is iterable and entry.output is not string and entry.output is not mapping and entry.output and entry.output.0.type == "tool_reference" -%}
                                {{- tool_references_to_response(entry.output) -}}
                            {%- else -%}
                                {{- tool_response(visible_text(entry.output)) -}}
                            {%- endif -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- else -%}
                    {%- set tk_id = id_of(m) -%}
                    {%- if tk_id == tc_id -%}
                        {{- render_tool_response(m) -}}
                    {%- endif -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endfor -%}
    {%- else -%}
        {%- for k in range(block_start, ns_blk.end + 1) -%}
            {{- render_tool_response(messages[k]) -}}
        {%- endfor -%}
    {%- endif -%}
{% endif -%}
{%- elif m.role == 'system' -%}
<|system|>{{ visible_text(m.content) }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    <|assistant|>{{- '<think>' -}}
{%- endif -%}"#;

fn tmpl() -> ChatTemplate {
    ChatTemplate::from_source_for_family(GLM5NEXT_TEMPLATE, "glm5next", Dict::new()).unwrap()
}

fn json_list(src: &str) -> Vec<Value> {
    match pyjson::loads(src).unwrap() {
        Value::List(items) => items,
        other => panic!("expected list, got {other:?}"),
    }
}

#[test]
fn renders_effort_levels_and_rejects_unknown_effort() {
    let t = tmpl();
    let msgs = json_list(r#"[{"role": "user", "content": "Hello"}]"#);

    let low = t
        .render(&msgs, &RenderOptions { enable_thinking: true, reasoning_effort: "low".into(), ..Default::default() })
        .unwrap();
    assert!(low.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Hello<|assistant|><think>"));

    let high = t
        .render(&msgs, &RenderOptions { enable_thinking: true, reasoning_effort: "high".into(), ..Default::default() })
        .unwrap();
    assert!(high.starts_with("[gMASK]<sop><|system|>Reasoning Effort: High<|user|>Hello<|assistant|><think>"));

    let max = t
        .render(&msgs, &RenderOptions { enable_thinking: true, reasoning_effort: "xhigh".into(), ..Default::default() })
        .unwrap();
    assert!(max.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Hello<|assistant|><think>"));

    let no_think = t
        .render(
            &msgs,
            &RenderOptions { enable_thinking: false, reasoning_effort: "high".into(), ..Default::default() },
        )
        .unwrap();
    assert!(no_think.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Low"));

    let bad = t.render(
        &msgs,
        &RenderOptions { enable_thinking: true, reasoning_effort: "turbo".into(), ..Default::default() },
    );
    assert!(matches!(bad, Err(Error::Value(_))));
}

#[test]
fn renders_tools_canonicalizes_arguments_sorts_tool_responses_and_respects_preserve_thinking() {
    let t = tmpl();
    let tools = json_list(
        r#"[
            {"type":"function","function":{"name":"weather","description":"Get weather","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}},
            {"type":"function","function":{"name":"ping","description":"Ping","defer_loading":true,"parameters":{"type":"object","properties":{}}}}
        ]"#,
    );
    let msgs = json_list(
        r#"[
            {"role":"user","content":"Check Austin and Tokyo."},
            {
                "role":"assistant",
                "reasoning_content":"Need two lookups.",
                "content":"",
                "tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Austin\",\"days\":3}"}},
                    {"id":"call_2","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Tokyo\",\"days\":1}"}},
                    {"id":"call_3","type":"function","function":{"name":"ping","arguments":null}}
                ]
            },
            {"role":"tool","tool_call_id":"call_2","content":"Tokyo 18C"},
            {"role":"tool","tool_call_id":"call_1","content":"Austin 27C"},
            {"role":"tool","tool_call_id":"call_3","content":[{"type":"tool_reference","name":"ping"}]},
            {"role":"user","content":"Summarize."}
        ]"#,
    );

    // preserve_thinking = false -> clear_thinking = true -> historical assistant reasoning before last user is cleared.
    let cleared = t
        .render(
            &msgs,
            &RenderOptions {
                enable_thinking: true,
                reasoning_effort: "high".into(),
                tools: tools.clone(),
                preserve_thinking: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(cleared.contains("<tools>"));
    assert!(!cleared.contains("\"strict\""));
    assert!(cleared.contains("<|assistant|><think></think>"));
    assert!(cleared.contains(
        "<tool_call>weather<arg_key>city</arg_key><arg_value>Austin</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"
    ));
    // Value::Null arguments normalized to {} so _args.items() renders cleanly.
    assert!(cleared.contains("<tool_call>ping</tool_call>"));
    // Tool responses re-ordered by assistant tool_call ID order (call_1, call_2, call_3 tool_reference).
    assert!(cleared.contains(
        "<|observation|><tool_response>Austin 27C</tool_response><tool_response>Tokyo 18C</tool_response><tool_response><tools>\n{\"name\": \"ping\""
    ));

    // preserve_thinking = true -> clear_thinking = false -> historical reasoning kept!
    let preserved = t
        .render(
            &msgs,
            &RenderOptions {
                enable_thinking: true,
                reasoning_effort: "high".into(),
                tools,
                preserve_thinking: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(preserved.contains("<|assistant|><think>Need two lookups.</think>"));
}

#[test]
fn multimodal_vision_flag_switches_between_image_markers_and_reminder() {
    let t = tmpl();
    let msgs = json_list(
        r#"[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"Describe this."}]}]"#,
    );
    let opts = RenderOptions { enable_thinking: true, reasoning_effort: "high".into(), ..Default::default() };

    let text_only = t.render_with_vision(&msgs, &opts, false).unwrap();
    assert!(text_only.contains("<reminder>You are unable to process this image"));
    assert!(!text_only.contains(BEGIN_OF_IMAGE));

    let with_vision = t.render_with_vision(&msgs, &opts, true).unwrap();
    let expected = format!("{BEGIN_OF_IMAGE}{IMAGE_PLACEHOLDER}{END_OF_IMAGE}Describe this.");
    assert!(with_vision.contains(&expected), "rendered: {with_vision}");
    assert!(!with_vision.contains("<reminder>"));
}

#[test]
fn stream_parser_is_chunk_split_invariant_across_think_content_and_parallel_tool_calls() {
    let sample = concat!(
        "Let me check both cities carefully.\nStep 1: call weather.",
        "</think>",
        "Checking now.\n",
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Austin</arg_value>",
        "<arg_key>days</arg_key><arg_value>3</arg_value>",
        "<arg_key>units</arg_key><arg_value>\"metric\"</arg_value></tool_call>",
        "<tool_call>get_time<arg_key>tz</arg_key><arg_value>America/Chicago</arg_value>",
        "<arg_key>details</arg_key><arg_value>{\"dst\":true}</arg_value></tool_call>",
        "<|endoftext|>",
        "ignored trailing garbage"
    );

    // Whole-string parse.
    let mut whole = Glm5NextStreamParser::new(true);
    let d0 = whole.feed(sample);
    let fin_whole = whole.finish("stop");
    assert!(whole.stopped());
    assert_eq!(fin_whole.finish_reason, "tool_calls");
    assert!(fin_whole.malformed.is_empty());
    assert_eq!(fin_whole.reasoning_content, "Let me check both cities carefully.\nStep 1: call weather.");
    assert_eq!(fin_whole.content, "Checking now.\n");
    assert_eq!(fin_whole.tool_calls.len(), 2);
    assert_eq!(d0.tool_calls.len(), 2);

    let call0_fn = fin_whole.tool_calls[0].get("function").unwrap();
    assert_eq!(call0_fn.get("name").and_then(Value::as_str), Some("get_weather"));
    let args0 = pyjson::loads(call0_fn.get("arguments").and_then(Value::as_str).unwrap()).unwrap();
    assert_eq!(args0.get("city").and_then(Value::as_str), Some("Austin"));
    assert!(matches!(args0.get("days"), Some(Value::Int(3))));
    assert_eq!(args0.get("units").and_then(Value::as_str), Some("metric"));

    let call1_fn = fin_whole.tool_calls[1].get("function").unwrap();
    assert_eq!(call1_fn.get("name").and_then(Value::as_str), Some("get_time"));
    let args1 = pyjson::loads(call1_fn.get("arguments").and_then(Value::as_str).unwrap()).unwrap();
    assert_eq!(args1.get("tz").and_then(Value::as_str), Some("America/Chicago"));
    assert!(matches!(args1.get("details").and_then(|d| d.get("dst")), Some(Value::Bool(true))));

    // Character-by-character streaming must produce byte-identical accumulated outputs.
    let mut char_by_char = Glm5NextStreamParser::new(true);
    let mut streamed_r = String::new();
    let mut streamed_c = String::new();
    let mut streamed_tc = 0usize;
    for ch in sample.chars() {
        let mut s = [0u8; 4];
        let delta = char_by_char.feed(ch.encode_utf8(&mut s));
        streamed_r.push_str(&delta.reasoning_content);
        streamed_c.push_str(&delta.content);
        streamed_tc += delta.tool_calls.len();
    }
    let fin_char = char_by_char.finish("stop");
    streamed_r.push_str(&fin_char.tail_reasoning_content);
    streamed_c.push_str(&fin_char.tail_content);

    assert_eq!(streamed_r, fin_whole.reasoning_content);
    assert_eq!(streamed_c, fin_whole.content);
    assert_eq!(streamed_tc, 2);
    assert_eq!(fin_char.reasoning_content, fin_whole.reasoning_content);
    assert_eq!(fin_char.content, fin_whole.content);
    assert_eq!(fin_char.finish_reason, fin_whole.finish_reason);
    assert!(fin_char.malformed.is_empty());
}

#[test]
fn stream_parser_handles_malformed_calls_empty_open_tool_call_and_eos_token_ids() {
    let mut p = Glm5NextStreamParser::new(true);
    p.feed("reasoning</think>ok <tool_call>broken<arg_key>k</arg_key>");
    let fin = p.finish("stop");
    assert_eq!(fin.reasoning_content, "reasoning");
    assert_eq!(fin.content, "ok ");
    assert!(fin.tool_calls.is_empty());
    assert_eq!(fin.malformed.len(), 1);
    assert_eq!(fin.finish_reason, "stop");

    // Regression (HIGH-6): bare open <tool_call> at EOF with empty remaining buffer must still record malformed!
    let mut bare = Glm5NextStreamParser::new(true);
    bare.feed("reason</think>hi <tool_call>");
    let fin_bare = bare.finish("stop");
    assert_eq!(fin_bare.reasoning_content, "reason");
    assert_eq!(fin_bare.content, "hi ");
    assert!(fin_bare.tool_calls.is_empty());
    assert_eq!(fin_bare.malformed.len(), 1, "bare <tool_call> at EOF must be diagnosed as unterminated");

    // Token-ID stop on any of [154820, 154827, 154829].
    for &eos in &EOS_TOKEN_IDS {
        let mut p2 = Glm5NextStreamParser::new(false);
        let d = p2.feed_token(Some(eos), "hello");
        assert!(p2.stopped());
        assert_eq!(d.content, "hello");
        let d2 = p2.feed("never");
        assert!(d2.content.is_empty());
    }
}

#[test]
fn tool_output_glm5next_flavor_validates_schema_preserves_newlines_and_enforces_tool_choice_none() {
    let tools = json_list(
        r#"[{"type":"function","function":{"name":"write_note","strict":true,"parameters":{"type":"object","required":["body","count"],"properties":{"body":{"type":"string"},"count":{"type":"integer"}},"additionalProperties":false}}}]"#,
    );
    let req = ToolRequest {
        tools: tools.clone(),
        tool_choice: Value::str("auto"),
        parallel_tool_calls: true,
        constraint: false,
    };
    let mut out = ToolOutput::new(Flavor::Glm5Next, req, true, false).unwrap();

    // Intentional leading and trailing newlines inside <arg_value> must be preserved verbatim (MEDIUM-8).
    let text = "Sure! <tool_call>write_note<arg_key>body</arg_key><arg_value>\nline1\nline2\n</arg_value><arg_key>count</arg_key><arg_value>42</arg_value></tool_call>";
    let mut visible = String::new();
    let mut deltas = Vec::new();
    for ch in text.chars() {
        let mut b = [0u8; 4];
        visible.push_str(&out.feed(ch.encode_utf8(&mut b)).unwrap());
        deltas.extend(out.take_deltas());
    }
    let (msg, final_deltas, reason) = out.finish("stop").unwrap();
    deltas.extend(final_deltas);

    assert_eq!(reason, "tool_calls");
    assert_eq!(visible, "Sure! ");
    assert!(!deltas.is_empty());
    let calls = match msg.get("tool_calls") {
        Some(Value::List(c)) => c,
        other => panic!("expected tool_calls list, got {other:?}"),
    };
    assert_eq!(calls.len(), 1);
    let f = calls[0].get("function").unwrap();
    assert_eq!(f.get("name").and_then(Value::as_str), Some("write_note"));
    let parsed = pyjson::loads(f.get("arguments").and_then(Value::as_str).unwrap()).unwrap();
    assert_eq!(parsed.get("body").and_then(Value::as_str), Some("\nline1\nline2\n"));
    assert!(matches!(parsed.get("count"), Some(Value::Int(42))));

    // Regression (HIGH-3): tool_choice == "none" must leak ZERO tool_calls deltas during streaming feed()!
    let none_req = ToolRequest {
        tools: tools.clone(),
        tool_choice: Value::str("none"),
        parallel_tool_calls: true,
        constraint: false,
    };
    let mut none_out = ToolOutput::new(Flavor::Glm5Next, none_req, true, false).unwrap();
    for ch in text.chars() {
        let mut b = [0u8; 4];
        let _ = none_out.feed(ch.encode_utf8(&mut b)).unwrap();
        assert!(none_out.take_deltas().is_empty(), "tool_choice=none must never emit streaming tool_calls deltas");
    }

    // Regression (MEDIUM-8): non-strict tool schema mismatch passes unchecked instead of aborting,
    // while strict tool schema mismatch fails closed.
    let loose_tools = json_list(
        r#"[{"type":"function","function":{"name":"write_note","strict":false,"parameters":{"type":"object","required":["body","count"],"properties":{"body":{"type":"string"},"count":{"type":"integer"}}}}}]"#,
    );
    let loose_req = ToolRequest {
        tools: loose_tools,
        tool_choice: Value::str("auto"),
        parallel_tool_calls: true,
        constraint: false,
    };
    let mut loose_out = ToolOutput::new(Flavor::Glm5Next, loose_req, false, false).unwrap();
    let missing_req_arg = "<tool_call>write_note<arg_key>body</arg_key><arg_value>only body</arg_value></tool_call>";
    let _ = loose_out.feed(missing_req_arg).unwrap();
    let (_, _, loose_reason) = loose_out.finish("stop").unwrap();
    assert_eq!(loose_reason, "tool_calls");

    // Verify canonicalize_messages rejects non-object JSON string arguments.
    let bad_msgs = json_list(r#"[{"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"write_note","arguments":"[1,2]"}}]}]"#);
    assert!(glm5next::canonicalize_messages(&bad_msgs, false).is_err());
}
