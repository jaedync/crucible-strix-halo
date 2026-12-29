use super::*;
use crate::sched::backend::{validate_ready_base, EngineConfig};
use crate::sched::batch_backend::{BatchOptions, BatchedEngineBackend};
use crate::sched::serial::{EngineBackend, SerialOptions};

fn fetch(backend: Arc<dyn Backend>) -> String {
    let record = Arc::new(Recorder::default());
    let script = Arc::new(Script { record: record.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions {
        model: "qwen4".into(),
        allowed_hosts: Some(vec![("127.0.0.1".into(), None)]),
        ..Default::default()
    };
    let service = Service::new(backend, script, opt, None, None, record.clone());
    let incoming = Incoming {
        command: "GET".into(),
        path: "/v1/identity".into(),
        headers: Some(Headers::new(vec![("Host".into(), "127.0.0.1:8790".into())])),
    };
    let wire = Wire {
        conn: Box::new(MemoryConn { record: record.clone(), body: vec![] }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: record.clone(),
        canary: false,
    };
    Handler::new(&service, wire, incoming).dispatch_raising().unwrap();
    let trace = record.0.lock().unwrap();
    assert_eq!(trace.status, [200]);
    trace.writes.concat()
}

#[test]
fn lora_ready_scalars_reach_identity_in_both_modes_without_paths() {
    let sha = "ab".repeat(32);
    for (batch, active) in [(false, 0), (true, 80)] {
        let ready = format!(
            r#"{{"event":"ready","context":32768,"protocol":"batch-v1","streams":1,
            "slot_contexts":[32768],"prefill_rows":2048,"lora_sha256":"{sha}","lora_rank":32,
            "lora_registered_modules":190,"lora_active_modules":{active},"lora_path":"/private/adapter",
            "model":{{"arch":"qwen4_moe","vocab":248320,"eos":248044,"layers":40,"hidden":2048}}}}"#
        );
        let launcher = Some(vec![
            "/bin/sh".into(),
            "-c".into(),
            r#"printf '%s\n' "$1"; exec cat >/dev/null"#.into(),
            "engine".into(),
            ready.replace('\n', ""),
        ]);
        let engine_options = vec!["--lora".into(), "/private/adapter".into()];
        let body = if batch {
            let b = BatchedEngineBackend::start(BatchOptions {
                streams: 1,
                launcher,
                engine_options,
                ..Default::default()
            })
            .unwrap();
            let body = fetch(b.clone());
            b.close().unwrap();
            body
        } else {
            let b = EngineBackend::start(SerialOptions { launcher, engine_options, ..Default::default() }).unwrap();
            let body = fetch(b.clone());
            b.close().unwrap();
            body
        };
        assert!(!body.contains("/private/") && !body.contains("lora_path"));
        let response = json(&body);
        let model = response.get("model").unwrap();
        assert_eq!(model.get("lora_sha256").and_then(Value::as_str), Some(sha.as_str()));
        assert!(matches!(model.get("lora_rank"), Some(Value::Int(32))));
        assert!(matches!(model.get("lora_registered_modules"), Some(Value::Int(190))));
        assert!(matches!(model.get("lora_active_modules"), Some(Value::Int(n)) if *n == active));
    }
}

#[test]
fn lora_ready_rejects_partial_or_invalid_metadata() {
    let mut cfg = EngineConfig::default();
    let base = r#"{"event":"ready","context":32768}"#;
    validate_ready_base(&mut cfg, &json(base)).unwrap();
    let good = format!(
        r#"{{"event":"ready","context":32768,"lora_sha256":"{}","lora_rank":32,
        "lora_registered_modules":1,"lora_active_modules":1}}"#,
        "f".repeat(64)
    );
    for bad in [
        good.replace(&"f".repeat(64), "/private/adapter"),
        good.replace(&"f".repeat(64), &"g".repeat(64)),
        good.replace(r#""lora_rank":32,"#, ""),
        good.replace(":32,", ":257,"),
        good.replace(":32,", ":true,"),
        good.replace(":1,", ":2147483648,"),
        good.replace(":1}", ":2}"),
        good.replace(":1}", ":-1}"),
    ] {
        let err = validate_ready_base(&mut cfg, &json(&bad)).unwrap_err();
        assert!(!format!("{err:?}").contains("/private/"));
    }
}
