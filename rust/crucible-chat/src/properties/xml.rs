use super::{cuts, functions, output, partitions, text};
use crate::glm5next::Glm5NextStreamParser;
use crate::thinking::{ThinkSplitter, END};
use crate::tools::output::Flavor;
use crate::tools::qwen4::{Qwen4ToolParser, StreamingParseResult};
use proptest::prelude::*;
use serde_json::json;

fn glm_call(arg: &str) -> String {
    format!("<tool_call>f<arg_key>x</arg_key><arg_value>{arg}</arg_value></tool_call>")
}

#[test]
fn glm_literal_value_end() {
    check_literal("</arg_value>");
}

#[test]
fn glm_literal_call_boundary() {
    check_literal("</tool_call><tool_call>");
}

#[test]
fn glm_literal_value_and_call_end() {
    check_literal("</arg_value></tool_call>");
}

fn check_literal(literal: &str) {
    let arg = json!({"text":literal});
    let input = glm_call(&arg.to_string());
    for pieces in partitions(&input, &[32, 48, 65]) {
        let mut p = Glm5NextStreamParser::new(false);
        for piece in &pieces {
            p.feed(piece);
        }
        let done = p.finish("stop");
        assert_eq!(functions(&done.tool_calls), [("f".into(), json!({"x":arg}))], "{literal}: {done:?}");
        assert!(done.content.is_empty());
        let req = output::request(true);
        let out = output::parse(Flavor::Glm5Next, &req, &pieces);
        assert_eq!(out, output::batch(Flavor::Glm5Next, &req, &input));
        assert_eq!(out.calls, functions(&done.tool_calls));
    }
}

#[test]
fn glm_scalar_string_can_quote_tag_sequences() {
    for text in ["</arg_value><arg_key>", "</arg_value></tool_call><tool_call>"] {
        let input = glm_call(&json!(text).to_string());
        for pieces in partitions(&input, &[32, 56]) {
            let mut parser = Glm5NextStreamParser::new(false);
            for piece in pieces {
                parser.feed(piece);
            }
            let done = parser.finish("stop");
            assert_eq!(functions(&done.tool_calls), [("f".into(), json!({"x":text}))]);
            assert!(done.malformed.is_empty() && done.content.is_empty());
        }
    }
}

#[test]
fn glm_adjacent_raw_quotes_stay_separate() {
    let call = |s: &str| format!("<tool_call>f<arg_key>雪</arg_key><arg_value>{s}</arg_value></tool_call>");
    for (first, second) in [("\"", "\""), ("[\"", "\"]"), (r#"{"a":""#, "\"}")] {
        let input = call(first) + &call(second);
        let expected = [first, second].map(|s| ("f".into(), json!({"雪":s})));
        for pieces in partitions(&input, &[17, 39, 65]) {
            let mut parser = Glm5NextStreamParser::new(false);
            for piece in &pieces {
                parser.feed(piece);
            }
            assert_eq!(functions(&parser.finish("stop").tool_calls), expected);
            assert_eq!(output::parse(Flavor::Glm5Next, &output::request(true), &pieces).calls, expected);
        }
    }
}

#[test]
fn glm_cut_value_cannot_take_a_quote_from_the_next_call() {
    let req = output::request(true);
    let opening = "<tool_call>f<arg_key>雪</arg_key><arg_value>";
    for (first, second) in [("\"", "\""), ("[\"", "\"]"), (r#"{"a":""#, "\"}")] {
        let cut = format!("{opening}{first}</tool_call>");
        let input = format!("{cut}{opening}{second}</arg_value></tool_call>");
        let batch = output::batch(Flavor::Glm5Next, &req, &input);
        assert!(batch.invalid.is_some() && batch.calls.is_empty(), "{batch:?}");
        for pieces in partitions(&input, &[cut.chars().count()]) {
            let run = output::parse(Flavor::Glm5Next, &req, &pieces);
            assert!(run.invalid.is_some() && run.calls.is_empty());
            assert_eq!(run.content, input);
        }
    }
}

#[test]
fn glm_open_call_closes_on_raw_string_and_non_strict_unclosed_delimiters() {
    for strict in [true, false] {
        let req = output::request(strict);
        for raw in ["\"hello", "{unclosed", "[item", "\""] {
            let input = format!("<tool_call>f<arg_key>雪</arg_key><arg_value>{raw}</arg_value></tool_call>");
            let mut out = crate::tools::output::ToolOutput::new(Flavor::Glm5Next, req.clone(), true, false).unwrap();
            let _ = out.feed(&input).unwrap();
            assert!(!out.open_call().unwrap(), "strict={strict} raw={raw:?} must close open_call");
            let (message, _, reason) = out.finish("stop").unwrap();
            assert_eq!(reason, "tool_calls");
            let calls = message.get("tool_calls").and_then(crate::Value::as_list).unwrap();
            assert_eq!(functions(calls), [("f".into(), json!({"雪": raw}))]);
        }
    }
}

#[test]
fn glm_trailing_prose_after_raw_quote_stays_separate() {
    for suffix in [
        " note \"</arg_value>",
        " note \"</arg_value><arg_key>",
        " note \"</arg_value><arg_key>y</arg_key><arg_value>1</arg_value>",
    ] {
        let input = format!("{}{suffix}", glm_call("\""));
        for pieces in partitions(&input, &[30, 56, 68]) {
            let mut parser = Glm5NextStreamParser::new(false);
            let mut content = String::new();
            for piece in pieces {
                content.push_str(&parser.feed(piece).content);
            }
            let done = parser.finish("stop");
            content.push_str(&done.tail_content);
            assert!(done.malformed.is_empty(), "{suffix}: {done:?}");
            assert_eq!(functions(&done.tool_calls), [("f".into(), json!({"x": "\""}))], "{suffix}");
            assert_eq!(done.content, suffix);
            assert_eq!(content, done.content);
        }
    }
}

#[test]
fn glm_strict_nullable_untyped_and_typed_parameters_close_open_call() {
    let tool = super::value(json!({"type":"function","function":{
        "name":"f", "strict":true, "parameters":{"type":"object","additionalProperties":false,
        "properties":{
            "opt":{"type":["string","null"]},
            "any":{},
            "obj":{"type":"object"},
            "arr":{"type":"array"},
            "num":{"type":"integer"},
            "flt":{"type":"number"},
            "nil":{"type":"null"},
            "flag":{"type":"boolean"},
            "a<b":{"type":"string"}
        }}
    }}));
    let req = crate::tools::output::ToolRequest {
        tools: vec![tool],
        tool_choice: crate::Value::str("auto"),
        parallel_tool_calls: true,
        constraint: true,
    };
    // Valid raw string values starting with quotes/braces on nullable or untyped strict parameters.
    for (key, raw) in [("opt", "\"hello"), ("opt", "\""), ("opt", "{unclosed"), ("any", "\"hello"), ("any", "[item")] {
        let input = format!("<tool_call>f<arg_key>{key}</arg_key><arg_value>{raw}</arg_value></tool_call>");
        let batch = output::batch(Flavor::Glm5Next, &req, &input);
        assert_eq!(batch.calls, [("f".into(), json!({key: raw}))], "{key} {raw:?}");
        for pieces in partitions(&input, &[18, 37, 52]) {
            assert_eq!(output::parse(Flavor::Glm5Next, &req, &pieces), batch, "{key} {raw:?}");
        }
    }
    // Adjacent raw quotes on a strict nullable string parameter must stay separate calls across all partitions.
    let pair = "<tool_call>f<arg_key>opt</arg_key><arg_value>\"</arg_value></tool_call>\
                <tool_call>f<arg_key>opt</arg_key><arg_value>\"</arg_value></tool_call>";
    for pieces in partitions(pair, &[25, 60]) {
        assert_eq!(
            output::parse(Flavor::Glm5Next, &req, &pieces).calls,
            [("f".into(), json!({"opt": "\""})), ("f".into(), json!({"opt": "\""}))]
        );
    }
    // Property names containing `<` must stay Open when chunked before `</arg_key>` after a JSON value with tags.
    let lt_call = "<tool_call>f<arg_key>any</arg_key><arg_value>{\"s\":\"</arg_value></tool_call>\"}</arg_value>\
                   <arg_key>a<b</arg_key><arg_value>ok</arg_value></tool_call>";
    let lt_batch = output::batch(Flavor::Glm5Next, &req, lt_call);
    assert_eq!(
        lt_batch.calls,
        [("f".into(), json!({"any": {"s": "</arg_value></tool_call>"}, "a<b": "ok"}))]
    );
    let split_mid_key = lt_call.find("a<b").unwrap() + 3;
    assert_eq!(
        output::parse(Flavor::Glm5Next, &req, &[&lt_call[..split_mid_key], &lt_call[split_mid_key..]]),
        lt_batch
    );
    for pieces in partitions(lt_call, &[split_mid_key, split_mid_key + 4]) {
        assert_eq!(output::parse(Flavor::Glm5Next, &req, &pieces), lt_batch);
    }
    // Multi-byte UTF-8 right before `</tool_call>` must stream cleanly across every char boundary.
    let utf8_call = "<tool_call>f<arg_key>opt</arg_key><arg_value>雪雪雪雪</arg_value></tool_call>";
    let utf8_batch = output::batch(Flavor::Glm5Next, &req, utf8_call);
    assert_eq!(utf8_batch.calls, [("f".into(), json!({"opt": "雪雪雪雪"}))]);
    for pieces in partitions(utf8_call, &[46, 55]) {
        assert_eq!(output::parse(Flavor::Glm5Next, &req, &pieces), utf8_batch);
    }
    // Malformed wrong-delimiter or invalid-escape values on non-string strict parameters must close open_call().
    for (key, bad) in [
        ("obj", "\"hello"),
        ("obj", "\""),
        ("obj", "{\"a\":\"\\u"),
        ("arr", "\"hello"),
        ("arr", "[item"),
        ("num", "\"hello"),
        ("flt", "\"hello"),
        ("nil", "\"hello"),
        ("flag", "{unclosed"),
    ] {
        let input = format!("<tool_call>f<arg_key>{key}</arg_key><arg_value>{bad}</arg_value></tool_call>");
        for (streaming, constraint) in [(false, false), (false, true), (true, false), (true, true)] {
            let req = crate::tools::output::ToolRequest { constraint, ..req.clone() };
            let mut out = crate::tools::output::ToolOutput::new(Flavor::Glm5Next, req, streaming, false).unwrap();
            let _ = out.feed(&input).unwrap();
            assert!(!out.open_call().unwrap(), "streaming={streaming} {key} {bad:?} must not stall open_call()");
            let (_, _, reason) = out.finish("stop").unwrap();
            // Only a stream with a grammar sends the name before the call ends.
            assert_eq!(reason, if streaming && constraint { "length" } else { "stop" });
            assert!(out.invalid.is_some(), "streaming={streaming} {key} {bad:?} must fail strict validation");
        }
    }
}

#[test]
fn glm_long_multi_parameter_stream_keeps_streaming_without_budget_exhaustion() {
    let mut props = serde_json::Map::new();
    for i in 0..20 {
        props.insert(format!("a{i}"), json!({"type": "string"}));
    }
    let tool = super::value(json!({"type":"function","function":{
        "name":"f", "strict":true,
        "parameters":{"type":"object","additionalProperties":false,"properties":props}
    }}));
    let req = crate::tools::output::ToolRequest {
        tools: vec![tool],
        tool_choice: crate::Value::str("auto"),
        parallel_tool_calls: true,
        constraint: true,
    };
    let mut out = crate::tools::output::ToolOutput::new(Flavor::Glm5Next, req, true, false).unwrap();
    let mut deltas = Vec::new();
    let mut prefix = String::from("<tool_call>f");
    for i in 0..19 {
        prefix.push_str(&format!("<arg_key>a{i}</arg_key><arg_value>v{i}</arg_value>"));
    }
    prefix.push_str("<arg_key>a19</arg_key><arg_value>");
    let _ = out.feed(&prefix).unwrap();
    deltas.extend(out.take_deltas());
    for _ in 0..1700 {
        let _ = out.feed("x").unwrap();
        deltas.extend(out.take_deltas());
    }
    let _ = out.feed("</arg_value></tool_call><tool_call>f<arg_key>a0</arg_key><arg_value>second</arg_value></tool_call>").unwrap();
    deltas.extend(out.take_deltas());
    assert!(!out.open_call().unwrap());
    let (message, tail, reason) = out.finish("stop").unwrap();
    assert!(tail.is_empty(), "all deltas should have streamed before finish");
    assert_eq!(reason, "tool_calls");
    let calls = message.get("tool_calls").and_then(crate::Value::as_list).unwrap();
    assert_eq!(calls.len(), 2);
    assert!(!deltas.is_empty());
}

#[test]
fn glm_repeated_cut_calls_and_long_trailing_prose_stay_linear() {
    // MEDIUM-1: 2,000 repeated cut raw calls followed by one valid call stay O(N) in both ToolOutput and Glm5NextStreamParser.
    let mut cut_seq = String::new();
    for _ in 0..2000 {
        cut_seq.push_str("<tool_call>f<arg_key>雪</arg_key><arg_value>a</tool_call>");
    }
    cut_seq.push_str("<tool_call>f<arg_key>雪</arg_key><arg_value>ok</arg_value></tool_call>");
    for strict in [true, false] {
        let mut out =
            crate::tools::output::ToolOutput::new(Flavor::Glm5Next, output::request(strict), true, false).unwrap();
        let _ = out.feed(&cut_seq).unwrap();
        assert!(!out.open_call().unwrap());
    }
    let mut cut_parser = Glm5NextStreamParser::new(false);
    let _ = cut_parser.feed(&cut_seq);
    let cut_done = cut_parser.finish("stop");
    assert_eq!(cut_done.malformed.len(), 2000);
    assert_eq!(functions(&cut_done.tool_calls), [("f".into(), json!({"雪": "ok"}))]);
    // A cut raw call followed by an empty call recovers the empty call cleanly.
    let mut rec_parser = Glm5NextStreamParser::new(false);
    let _ = rec_parser.feed("<tool_call>f<arg_key>x</arg_key><arg_value>a</tool_call><tool_call>g</tool_call>");
    let rec_done = rec_parser.finish("stop");
    assert_eq!(rec_done.malformed.len(), 1);
    assert_eq!(functions(&rec_done.tool_calls), [("g".into(), json!({}))]);
    // MEDIUM-2: 10,000 streamed prose chunks after a raw quote call stay O(N).
    let mut parser = Glm5NextStreamParser::new(false);
    let _ = parser.feed(&glm_call("\""));
    for _ in 0..10_000 {
        let _ = parser.feed("word ");
    }
    let done = parser.finish("stop");
    assert!(done.malformed.is_empty());
    assert_eq!(functions(&done.tool_calls), [("f".into(), json!({"x": "\""}))]);
    assert_eq!(done.content.len(), 50_000);
}

#[test]
fn glm_strict_object_quotes_multi_argument_sequence_and_replaces_lone_surrogates() {
    let embedded = json!({"k": "a</arg_value><arg_key>雪</arg_key><arg_value>b"});
    let input = glm_call(&embedded.to_string());
    let req = output::request(true);
    let mut out = crate::tools::output::ToolOutput::new(Flavor::Glm5Next, req.clone(), true, false).unwrap();
    let _ = out.feed(&input).unwrap();
    assert!(!out.open_call().unwrap());
    let batch = output::batch(Flavor::Glm5Next, &req, &input);
    assert_eq!(batch.calls, [("f".into(), json!({"x": embedded}))]);
    for pieces in partitions(&input, &[24, 48, 72]) {
        assert_eq!(output::parse(Flavor::Glm5Next, &req, &pieces), batch);
    }

    // Schemaless parser must apply the same lone-surrogate replacement in both framing and decoding.
    let lone = glm_call(r#""\ud800</arg_value>""#);
    let mut parser = Glm5NextStreamParser::new(false);
    parser.feed(&lone);
    let done = parser.finish("stop");
    assert!(done.malformed.is_empty(), "{done:?}");
    assert_eq!(functions(&done.tool_calls), [("f".into(), json!({"x": "\u{fffd}</arg_value>"}))]);
}

#[test]
fn glm_many_unclosed_raw_arguments_scan_linearly() {
    for raw in ["{", "\"", "[\""] {
        let mut body = String::from("<tool_call>f");
        for i in 0..2000 {
            body.push_str(&format!("<arg_key>a{i}</arg_key><arg_value>{raw}</arg_value>"));
        }
        body.push_str("</tool_call>");
        let mut parser = Glm5NextStreamParser::new(false);
        parser.feed(&body);
        let done = parser.finish("stop");
        assert!(done.malformed.is_empty(), "{raw}: {:?}", done.malformed);
        assert_eq!(done.tool_calls.len(), 1);
        let args = done.tool_calls[0].get("function").unwrap().get("arguments").unwrap().as_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(args).unwrap();
        assert_eq!(parsed.as_object().unwrap().len(), 2000);
        assert_eq!(parsed["a0"], raw);
        assert_eq!(parsed["a1999"], raw);
    }
}

#[test]
fn glm_tool_choice_none_emits_no_calls_and_closes_open_call() {
    let mut req = output::request(true);
    req.tool_choice = crate::Value::str("none");
    let input = format!("prose {}", glm_call(r#"{"a":1}"#));
    for pieces in partitions(&input, &[11, 29]) {
        let mut out = crate::tools::output::ToolOutput::new(Flavor::Glm5Next, req.clone(), true, false).unwrap();
        for piece in pieces {
            let _ = out.feed(piece).unwrap();
            assert!(out.take_deltas().is_empty());
        }
        assert!(!out.open_call().unwrap());
        let (message, tail, reason) = out.finish("stop").unwrap();
        assert!(tail.is_empty());
        assert_eq!(reason, "stop");
        assert_eq!(out.invalid.as_deref(), Some("tool_choice"));
        assert!(message.get("tool_calls").is_none());
        assert_eq!(message.get("content").and_then(crate::Value::as_str), Some(input.as_str()));
    }
}

#[test]
fn glm_stop_limits_the_json_scan() {
    let input = format!("{}<|user|>\"</arg_value></tool_call>", glm_call("\""));
    for pieces in partitions(&input, &[input.find("<|user|>").unwrap() + "<|user|>".len()]) {
        let mut parser = Glm5NextStreamParser::new(false);
        for piece in pieces {
            parser.feed(piece);
        }
        assert!(parser.stopped());
        assert_eq!(functions(&parser.finish("stop").tool_calls), [("f".into(), json!({"x":"\""}))]);
    }
}

#[test]
fn glm5next_stream_and_call_stream_stay_linear_on_open_json_and_literal_close_tags() {
    use crate::tools::frame::scan_meter;

    // (a) Glm5NextStreamParser fed 2,000 chunks inside an open JSON array plus 1,000 literal `</tool_call>`
    // inside a JSON string must scan linearly in input length.
    let mut chunks: Vec<String> = Vec::new();
    chunks.push("<tool_call>f<arg_key>x</arg_key><arg_value>[\"".into());
    for _ in 0..1_000 {
        chunks.push("</tool_call>".into());
    }
    chunks.push("\"".into());
    for i in 0..1_000 {
        chunks.push(format!(",{i}"));
    }
    chunks.push("]</arg_value></tool_call>".into());
    let input: String = chunks.concat();

    scan_meter::reset();
    let mut parser = Glm5NextStreamParser::new(false);
    for chunk in &chunks {
        let _ = parser.feed(chunk);
    }
    let done = parser.finish("stop");
    let scanned_stream = scan_meter::get();
    assert!(done.malformed.is_empty(), "{:?}", done.malformed);
    assert_eq!(done.tool_calls.len(), 1);
    assert!(
        scanned_stream <= 4 * input.len(),
        "Glm5NextStreamParser scanned {scanned_stream} bytes for {} input bytes (limit {})",
        input.len(),
        4 * input.len()
    );

    // (b) ToolCallStream(Flavor::Glm5Next) strict tool with 20 properties and 2,000 literal `</tool_call>`
    // inside a JSON string value must scan linearly without resetting WorkBudget.
    let mut props = serde_json::Map::new();
    for i in 0..20 {
        props.insert(format!("a{i}"), json!({"type": "string"}));
    }
    props.insert("obj".into(), json!({"type": "object"}));
    let tool = super::value(json!({"type":"function","function":{
        "name":"f", "strict":true,
        "parameters":{"type":"object","additionalProperties":false,"properties":props}
    }}));
    let req = crate::tools::output::ToolRequest {
        tools: vec![tool],
        tool_choice: crate::Value::str("auto"),
        parallel_tool_calls: true,
        constraint: true,
    };
    let mut call_chunks: Vec<String> = vec!["<tool_call>f".into()];
    for i in 0..20 {
        call_chunks.push(format!("<arg_key>a{i}</arg_key><arg_value>v{i}</arg_value>"));
    }
    call_chunks.push("<arg_key>obj</arg_key><arg_value>{\"s\":\"".into());
    for _ in 0..2_000 {
        call_chunks.push("</tool_call>".into());
    }
    call_chunks.push("\"}</arg_value></tool_call>".into());
    let call_input: String = call_chunks.concat();

    scan_meter::reset();
    let mut out = crate::tools::output::ToolOutput::new(Flavor::Glm5Next, req.clone(), true, false).unwrap();
    for chunk in &call_chunks {
        let _ = out.feed(chunk).unwrap();
        let _ = out.take_deltas();
    }
    let scanned_call = scan_meter::get();
    assert!(!out.open_call().unwrap());
    let (msg, tail, reason) = out.finish("stop").unwrap();
    assert!(tail.is_empty(), "all deltas should stream before finish");
    assert_eq!(reason, "tool_calls");
    let calls = msg.get("tool_calls").and_then(crate::Value::as_list).unwrap();
    assert_eq!(calls.len(), 1);
    assert!(
        scanned_call <= 4 * call_input.len(),
        "ToolCallStream(Glm5Next) scanned {scanned_call} bytes for {} input bytes (limit {})",
        call_input.len(),
        4 * call_input.len()
    );
}

#[test]
fn qwen4_tool_parser_open_param_and_many_calls_scan_linearly() {
    use crate::tools::frame::scan_meter;

    let tools = output::request(false).tools;
    let one_call = "<tool_call>\n<function=f>\n<parameter=x>\nabc\n</parameter>\n</function>\n</tool_call>";
    let big_body = "0123456789abcdef".repeat(4_000);
    let big_call = format!(
        "<tool_call>\n<function=f>\n<parameter=x>\n{big_body}\n</parameter>\n</function>\n</tool_call>"
    );
    let total_len = one_call.len() * 1_000 + big_call.len();

    scan_meter::reset();
    let mut parser = Qwen4ToolParser::new();
    let mut count = 0usize;
    for _ in 0..1_000 {
        let r = parser.parse_streaming_increment(one_call, &tools).unwrap();
        count += r.calls.len();
    }
    for bytes in big_call.as_bytes().chunks(16) {
        let piece = std::str::from_utf8(bytes).unwrap();
        let r = parser.parse_streaming_increment(piece, &tools).unwrap();
        count += r.calls.len();
    }
    count += parser.finish(&tools).unwrap().calls.len();
    let scanned = scan_meter::get();
    assert_eq!(count, 1_001);
    assert!(
        scanned <= 4 * total_len,
        "Qwen4ToolParser scanned {scanned} bytes for {total_len} input bytes (limit {})",
        4 * total_len
    );
}

#[test]
fn hy4_call_stream_scan_counter_stays_linear() {
    use crate::tools::frame::scan_meter;
    use crate::tools::hy4::{ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END, CALL, CALLS, CALLS_END, CALL_END};

    // (a) 32 KiB key fed in 16-byte chunks into hy4_key.
    let free_tool = super::value(json!({"type":"function","function":{
        "name":"free", "parameters":{"type":"object"}
    }}));
    let req_free = crate::tools::output::ToolRequest {
        tools: vec![free_tool],
        tool_choice: crate::Value::str("auto"),
        parallel_tool_calls: true,
        constraint: true,
    };
    let long_key = "k".repeat(32_768);
    let key_input = format!(
        "{CALLS}{CALL}free{ARG_KEY}{long_key}{ARG_KEY_END}{ARG_VALUE}1{ARG_VALUE_END}{CALL_END}{CALLS_END}"
    );
    scan_meter::reset();
    let mut out = crate::tools::output::ToolOutput::new(Flavor::Hy4, req_free, true, false).unwrap();
    for bytes in key_input.as_bytes().chunks(16) {
        let piece = std::str::from_utf8(bytes).unwrap();
        let _ = out.feed(piece).unwrap();
        let _ = out.take_deltas();
    }
    let (_, _, reason) = out.finish("stop").unwrap();
    let scanned_key = scan_meter::get();
    assert_eq!(reason, "tool_calls");
    assert!(
        scanned_key <= 4 * key_input.len(),
        "Hy4 hy4_key scanned {scanned_key} bytes for {} input bytes (limit {})",
        key_input.len(),
        4 * key_input.len()
    );

    // (b) Strict JSON object containing 2,000 literal `</arg_value:opensource>` tokens into hy4_value_end.
    let strict_tool = super::value(json!({"type":"function","function":{
        "name":"put", "strict":true,
        "parameters":{"type":"object","additionalProperties":false,"properties":{"obj":{"type":"object"}}}
    }}));
    let req_strict = crate::tools::output::ToolRequest {
        tools: vec![strict_tool],
        tool_choice: crate::Value::str("auto"),
        parallel_tool_calls: true,
        constraint: true,
    };
    let mut chunks: Vec<String> = vec![format!("{CALLS}{CALL}put{ARG_KEY}obj{ARG_KEY_END}{ARG_VALUE}{{\"s\":\"")];
    for _ in 0..2_000 {
        chunks.push(ARG_VALUE_END.into());
    }
    chunks.push(format!("\"}}{ARG_VALUE_END}{CALL_END}{CALLS_END}"));
    let obj_input: String = chunks.concat();

    scan_meter::reset();
    let mut out = crate::tools::output::ToolOutput::new(Flavor::Hy4, req_strict, true, false).unwrap();
    for chunk in &chunks {
        let _ = out.feed(chunk).unwrap();
        let _ = out.take_deltas();
    }
    let (msg, _, reason) = out.finish("stop").unwrap();
    let scanned_obj = scan_meter::get();
    assert_eq!(reason, "tool_calls");
    let calls = msg.get("tool_calls").and_then(crate::Value::as_list).unwrap();
    assert_eq!(calls.len(), 1);
    assert!(
        scanned_obj <= 4 * obj_input.len(),
        "Hy4 hy4_value_end scanned {scanned_obj} bytes for {} input bytes (limit {})",
        obj_input.len(),
        4 * obj_input.len()
    );
}

fn qwen_call(arg: &str) -> String {
    format!("<tool_call>\n<function=f>\n<parameter=x>\n{arg}\n</parameter>\n</function>\n</tool_call>")
}

proptest! {
    #[test]
    fn strict_json_and_parallel_calls(
        s in text(), cuts in cuts(), truncated in any::<bool>(), constraint in any::<bool>(),
    ) {
        let arg = json!({"k":[s,"</tool_call><tool_call>","</parameter>","</arg_value></tool_call>"]});
        let raw = arg.to_string();
        let req = crate::tools::output::ToolRequest { constraint, ..output::request(true) };
        for (flavor, first, empty) in [
            (Flavor::Glm5Next, glm_call(&raw), "<tool_call>f</tool_call>"),
            (Flavor::Qwen4, qwen_call(&raw), "<tool_call>\n<function=f>\n</function>\n</tool_call>"),
        ] {
            let mut input = format!("雪{first}{empty}");
            if truncated {
                input.pop();
            }
            let batch = output::batch(flavor, &req, &input);
            let whole = output::parse(flavor, &req, &[&input]);
            prop_assert_eq!((&batch.content, &batch.calls), (&whole.content, &whole.calls));
            if truncated && constraint {
                prop_assert_eq!(&whole.content, &input);
                prop_assert!(whole.invalid.is_some() && whole.calls.is_empty());
            } else if truncated {
                // A strict call needs all its end tags. The complete call before it stands.
                prop_assert_eq!(whole.invalid.as_deref(), Some("incomplete_call"));
                prop_assert_eq!(&whole.content, &format!("雪{}", &empty[..empty.len() - 1]));
                prop_assert_eq!(&whole.calls, &vec![("f".into(), json!({"x":arg}))]);
            } else {
                prop_assert_eq!(whole.content.as_str(), "雪");
                prop_assert_eq!(whole.reason.as_str(), "tool_calls");
                prop_assert_eq!(&whole.calls, &vec![("f".into(), json!({"x":arg})), ("f".into(), json!({}))]);
            }
            for pieces in partitions(&input, &cuts).into_iter().skip(1) {
                prop_assert_eq!(&output::parse(flavor, &req, &pieces), &whole);
            }
        }
    }

    #[test]
    fn qwen_detector_matches_batch(s in text(), cuts in cuts(), complete in any::<bool>()) {
        let args = json!({"text":s, "tags":"<think></tool_call>"});
        let mut raw = format!("雪{}<tool_call><function=f></function></tool_call>", qwen_call(&args.to_string()));
        if !complete {
            raw.pop();
        }
        let tools = output::request(false).tools;
        let batch = Qwen4ToolParser::detect_and_parse(&raw, &tools).unwrap();
        prop_assert_eq!(batch.calls.len(), 1 + usize::from(complete));
        prop_assert_eq!(
            serde_json::from_str::<serde_json::Value>(&batch.calls[0].parameters).unwrap(),
            json!({"x":args})
        );
        for pieces in partitions(&raw, &cuts) {
            let mut parser = Qwen4ToolParser::new();
            let mut actual = StreamingParseResult::default();
            for part in pieces {
                let delta = parser.parse_streaming_increment(part, &tools).unwrap();
                actual.normal_text.push_str(&delta.normal_text);
                actual.calls.extend(delta.calls);
            }
            let tail = parser.finish(&tools).unwrap();
            actual.normal_text.push_str(&tail.normal_text);
            actual.calls.extend(tail.calls);
            prop_assert_eq!(&actual, &batch);
        }
    }

    #[test]
    fn glm_channels_and_eof(s in text(), cuts in cuts(), closed in any::<bool>(), raw in any::<bool>()) {
        // The generated reasoning must not contain a second channel or turn boundary.
        let s = s
            .replace("</think>", "&lt;/think>")
            .replace("<|user|>", "&lt;|user|>")
            .replace("<|endoftext|>", "&lt;|endoftext|>")
            .replace("<|observation|>", "&lt;|observation|>");
        let arg = if raw { format!("{{unclosed:{s}") } else { json!([s, "</arg_value>"]).to_string() };
        let expected = if raw { json!(arg) } else { json!([s, "</arg_value>"]) };
        let mut input = format!("{s}</think>雪{}<tool_call>f</tool_call>", glm_call(&arg));
        if !closed {
            input.pop();
        }
        for pieces in partitions(&input, &cuts) {
            let mut parser = Glm5NextStreamParser::new(true);
            let (mut thought, mut answer, mut calls) = (String::new(), String::new(), Vec::new());
            for part in pieces {
                let delta = parser.feed(part);
                thought.push_str(&delta.reasoning_content);
                answer.push_str(&delta.content);
                calls.extend(delta.tool_calls);
            }
            let done = parser.finish("stop");
            thought.push_str(&done.tail_reasoning_content);
            answer.push_str(&done.tail_content);
            calls.extend(done.tail_tool_calls);
            prop_assert_eq!((&thought, answer.as_str()), (&s, "雪"));
            prop_assert_eq!((done.reasoning_content, done.content), (thought, answer));
            prop_assert_eq!(done.malformed.len(), usize::from(!closed));
            let mut want = vec![("f".into(), json!({"x":expected}))];
            if closed {
                want.push(("f".into(), json!({})));
            }
            prop_assert_eq!(functions(&done.tool_calls), want.clone());
            let streamed: Vec<_> =
                calls.iter().map(|d| d.get("tool_calls").unwrap().as_list().unwrap()[0].clone()).collect();
            prop_assert_eq!(functions(&streamed), want);
        }
    }

    #[test]
    fn thinking_closes_once_or_flushes(s in text(), reply in text(), cuts in cuts(), end in 0..=8usize) {
        let mut input = format!("\n\n{s}{}", &END[..end]);
        if end == END.len() {
            input.push_str(&format!("\n{reply}</think>"));
        }
        let (left, right) = input.split_once(END).unwrap_or((&input, ""));
        for parts in partitions(&input, &cuts) {
            let mut p = ThinkSplitter::new(true, END, None);
            let (mut reasoning, mut answer) = (String::new(), String::new());
            for piece in parts {
                let (r, a) = p.feed(piece, None);
                reasoning.push_str(&r);
                answer.push_str(&a);
            }
            let (r, a) = p.flush();
            reasoning.push_str(&r);
            answer.push_str(&a);
            prop_assert_eq!(reasoning.as_str(), left.trim_start_matches('\n'));
            prop_assert_eq!(answer.as_str(), right.trim_start_matches('\n'));
            prop_assert_eq!((p.reasoning, p.answer), (reasoning, answer));
        }
    }
}
