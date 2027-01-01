use super::*;

#[test]
fn marker_ids_are_independent_of_special_flags() {
    for config in [CONFIG.to_owned(), CONFIG.replacen("false", "true", 3)] {
        for version in [Version::K3, Version::K31Pro] {
            let tk = Tokenizer::from_text(&ranks(), &config, Profile { version, ..spec() }).unwrap();
            let mut ids = vec![O, 314, S, 97, C, 314, S, O, 315, S];
            ids.extend(tk.encode("<|open|>think<|sep|>").unwrap());
            ids.extend([C, 315, S, E]);
            let output = parse(&tk, Channel::Idle, &policy(), LIMIT, &ids, "stop").unwrap();
            assert_eq!(output.delta.reasoning_content, "a");
            assert_eq!(output.delta.content, "<|open|>think<|sep|>");
        }
    }
}

#[test]
fn incomplete_utf8_before_control_and_at_eof_uses_replacement() {
    for suffix in [vec![C, 315, S], vec![E], vec![]] {
        for raw in [vec![0xf0, 0x9f], vec![0xff], vec![0xc2, 97, 0xe0, 0x80, 0x80], vec![0xf0, 0x9f, 0x92, 0xa1]] {
            let mut ids: Vec<_> = raw.iter().copied().map(u32::from).collect();
            ids.extend(&suffix);
            for split in 0..=ids.len() {
                let req = policy();
                let mut p = Parser::new(&TK, Channel::Response, &req, LIMIT).unwrap();
                let mut output = p.feed(&ids[..split]).unwrap();
                output.append(p.feed(&ids[split..]).unwrap());
                output.append(p.finish("stop").unwrap().delta);
                assert_eq!(output.content, String::from_utf8_lossy(&raw));
            }
        }
    }
}

#[test]
fn ignore_noise_outside_channels_but_not_in_tool_calls() {
    let s = " \n↑think§draft↑aside§more↓aside§↓think§↑response§final↓response§trailer¶";
    let out = unary(s, Channel::Idle, &policy(), "stop").unwrap();
    assert_eq!(out.delta.reasoning_content, "draftmore");
    assert_eq!(out.delta.content, "final");
    let prefilled = unary("a↑aside§b↓aside§↓think§↑response§ok", Channel::Think, &policy(), "stop").unwrap();
    assert_eq!(prefilled.delta.reasoning_content, "ab");
    assert_eq!(prefilled.delta.content, "ok");
    let unknown =
        unary("↑think§a↑note with arbitrary attributes§b↓note§↓think§", Channel::Idle, &policy(), "stop").unwrap();
    assert_eq!(unknown.delta.reasoning_content, "ab");
    let with_tools = unary(&format!("yes↓response§noise{}", two()), Channel::Response, &policy(), "stop").unwrap();
    assert_eq!(with_tools.delta.tool_calls.len(), 2);
    assert_eq!(with_tools.delta.content, "yes");
    for bad in ["↑tools§↑aside§", r#"↑tools§↑call tool="echo" index="1"§↑aside§"#] {
        assert!(unary(bad, Channel::Idle, &policy(), "stop").is_err());
    }
}

#[test]
fn untyped_argument_defaults_to_raw_string() {
    let body = r#"↑tools§↑call tool="echo" index="1"§↑argument key="k"§123↓argument§↓call§↓tools§"#;
    let out = unary(body, Channel::Response, &policy(), "stop").unwrap();
    assert_eq!(normalize(&out.delta).2, [r#"{"k":"123"}"#]);
}

#[test]
fn only_strict_schema_mismatches_reject_well_formed_calls() {
    let mut req = policy();
    for strict in [false, true] {
        let def = r#"{"type":"function","function":{"name":"echo","strict":STRICT,"parameters":{"type":"object","required":["missing"]}}}"#;
        req.tools = vec![v(&def.replace("STRICT", &strict.to_string()))];
        let result = unary(&two(), Channel::Response, &req, "stop");
        assert_eq!(result.is_err(), strict);
        if let Ok(out) = result {
            assert!(out.delta.tool_calls.iter().all(|call| call.unchecked == ["schema_mismatch"]));
        }
        assert!(unary(&two().replace("2.5", "false"), Channel::Response, &req, "stop").is_err());
    }
}

#[test]
fn canonical_image_parts_preserve_source_order() {
    let messages = v(r#"[{"role":"user","content":[{"type":"image"},{"type":"text","text":"A"},{"type":"image"}]}]"#);
    let prompt = render(&TK, messages.as_list().unwrap(), &policy(), Options::default()).unwrap();
    assert_eq!(
        prompt.media_order,
        [MediaSource { message_index: 0, part_index: 0 }, MediaSource { message_index: 0, part_index: 2 }]
    );
    assert!(prompt.ids.windows(3).any(|s| s == [MEDIA, 65, MEDIA]));
}
