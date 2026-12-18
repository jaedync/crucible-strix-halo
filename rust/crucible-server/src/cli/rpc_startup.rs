//! The parity-test Startup: main() runs here, and each collaborator is the Python name of server/__main__.py in the
//! test process, looked up at call time (a test's patch applies). The calls go over the control connection that sent
//! the "main" op, so the test process runs them in the thread that called main() (signal.signal works there, and a
//! KeyboardInterrupt of serve_forever arrives as in Python). The watchdog thread reads the backend and the server
//! over the RPC socket (rpc.py op "startup").
//!
//! Only a binary started with --test-rpc reaches this module.
use super::defaults::{Field, PyDefaults};
use super::formats::Num;
use super::ip::Ip;
use super::memory_fit::{Holder, MemoryFit};
use super::sd_notify::{Fatal, Fault, LogFn, WatchTarget};
use super::startup::{Call, Class, Flow, Raised, Startup, Stream, A, R};
use crate::{dict, Dict, Value};
use base64::Engine as _;
use crucible_chat::pyjson;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::Arc;

/// The value of one argument, as the Python side decodes it (startup.py arg()).
fn enc(a: &A<i64>) -> Value {
    match a {
        A::V(v) => v.clone(),
        A::Path(p) => Value::Dict(dict! {"__path__" => p.as_str()}),
        A::Tuple(items) => Value::Dict(dict! {"__tuple__" => Value::List(items.iter().map(enc).collect())}),
        A::Obj(h) => Value::Dict(dict! {"__obj__" => *h}),
        A::Bytes(b) => Value::Dict(dict! {"__bytes__" => base64::engine::general_purpose::STANDARD.encode(b)}),
    }
}

fn enc_call(call: &Call<i64>) -> (Value, Value) {
    let args = Value::List(call.args.iter().map(enc).collect());
    let kwargs =
        Value::List(call.kwargs.iter().map(|(k, v)| Value::List(vec![Value::str(k.as_str()), enc(v)])).collect());
    (args, kwargs)
}

fn s(d: &Dict, k: &str) -> String {
    d.get(k).and_then(Value::as_str).unwrap_or_default().to_string()
}

fn raised_of(v: &Value) -> Raised {
    let d = v.as_dict().cloned().unwrap_or_default();
    let class = match d.get("class").and_then(Value::as_str) {
        Some("keyboard") => Class::KeyboardInterrupt,
        Some("admission") => Class::AdmissionRefused,
        Some("exception") => Class::Exception,
        _ => Class::BaseException,
    };
    Raised {
        class,
        kind: s(&d, "kind"),
        text: s(&d, "text"),
        capture_error: d.get("capture_error").is_some_and(Value::truthy),
        handle: crate::pyval::as_int(d.get("handle")),
    }
}

/// The control connection is gone (the test process closed it): every later call fails at once.
fn lost() -> Raised {
    Raised {
        class: Class::BaseException,
        kind: "RustParityLost".into(),
        text: "the control connection of main() closed".into(),
        capture_error: false,
        handle: None,
    }
}

pub struct RpcStartup<'a> {
    reader: &'a mut BufReader<UnixStream>,
    writer: &'a mut UnixStream,
    info: Dict,
    env: HashMap<String, String>,
    dead: bool,
}

impl RpcStartup<'_> {
    /// One call into the test process: the result, or the exception that the Python call raised.
    fn call(&mut self, name: &str, mut fields: Dict) -> R<Value> {
        if self.dead {
            return Err(lost());
        }
        fields.insert("call".into(), Value::str(name));
        let line =
            pyjson::dumps_with(&Value::Dict(fields), &pyjson::DumpOptions::compact()).expect("finite values") + "\n";
        let mut reply = String::new();
        if self.writer.write_all(line.as_bytes()).is_err() || self.reader.read_line(&mut reply).unwrap_or(0) == 0 {
            self.dead = true;
            return Err(lost());
        }
        match pyjson::loads(&reply) {
            Ok(Value::Dict(mut d)) => {
                if let Some(r) = d.get("raised") {
                    return Err(raised_of(r));
                }
                Ok(d.shift_remove("ok").unwrap_or(Value::Null))
            }
            _ => {
                self.dead = true;
                Err(lost())
            }
        }
    }

    /// name(*args, **kwargs) of a name of the whitelist (startup.py NAMES): a handle of the result.
    fn make(&mut self, name: &str, call: &Call<i64>) -> R<i64> {
        let (args, kwargs) = enc_call(call);
        let v = self.call("new", dict! {"name" => name, "args" => args, "kwargs" => kwargs})?;
        crate::pyval::as_int(Some(&v)).ok_or_else(lost)
    }

    fn method(&mut self, obj: i64, name: &str) -> R<()> {
        self.call("method", dict! {"obj" => obj, "name" => name}).map(|_| ())
    }

    fn on(&mut self, name: &str, obj: i64) -> R<Value> {
        self.call(name, dict! {"obj" => obj})
    }

    fn defaults(&mut self, d: &PyDefaults, outer: bool) -> R<i64> {
        let mut call = Call::new(vec![]);
        for (name, field) in &d.fields {
            let value = match field {
                Field::Num(Num::Int(i)) => A::int(*i),
                Field::Num(Num::Float(f)) => A::V(Value::Float(*f)),
                Field::Max => A::str(super::run::MAX_ALL),
                Field::Str(s) => A::str(s),
                Field::NonThinking(nt) => A::Obj(self.defaults(nt, false)?),
            };
            call = call.kw(name, value);
        }
        if outer && call.get("non_thinking").is_none() {
            call = call.kw("non_thinking", A::none());
        }
        self.make("ServerDefaults.checked", &call)
    }
}

fn int_of(v: Option<&Value>) -> i64 {
    crate::pyval::as_int(v).unwrap_or(0)
}

impl Startup for RpcStartup<'_> {
    type Obj = i64;

    fn argv(&self) -> Vec<String> {
        match self.info.get("argv") {
            Some(Value::List(l)) => l.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect(),
            _ => vec![],
        }
    }
    fn prog(&self) -> String {
        s(&self.info, "prog")
    }
    fn columns(&self) -> usize {
        int_of(self.info.get("columns")).max(0) as usize
    }
    fn pid(&self) -> i64 {
        int_of(self.info.get("pid"))
    }
    fn cwd(&self) -> PathBuf {
        PathBuf::from(s(&self.info, "cwd"))
    }
    fn uid(&self) -> u32 {
        int_of(self.info.get("uid")) as u32
    }
    fn root(&self) -> PathBuf {
        PathBuf::from(s(&self.info, "root"))
    }
    fn env(&self, name: &str) -> Option<String> {
        self.env.get(name).cloned()
    }
    fn env_pop(&mut self, name: &str) -> Option<String> {
        self.env.remove(name);
        match self.call("env_pop", dict! {"name" => name}) {
            Ok(Value::Str(v)) => Some(v),
            _ => None,
        }
    }
    fn env_set(&mut self, name: &str, value: &str) {
        self.env.insert(name.into(), value.into());
        // A failure here is a lost connection: the next collaborator call reports it.
        let _ = self.call("env_set", dict! {"name" => name, "value" => value});
    }
    fn write(&mut self, stream: Stream, text: &str) {
        let name = if stream == Stream::Stdout { "stdout" } else { "stderr" };
        // As print(): a write that fails raises in the caller only for a lost connection, which the next call reports.
        let _ = self.call("write", dict! {"stream" => name, "text" => text});
    }
    fn log(&self) -> LogFn {
        Arc::new(|line: &str| {
            crate::rpc::call(dict! {"op" => "stderr", "text" => format!("{line}\n")});
        })
    }
    fn container_markers(&mut self) -> Vec<String> {
        match self.call("container_markers", Dict::new()) {
            Ok(Value::List(l)) => l.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
            _ => vec![],
        }
    }
    fn tower_fault(&mut self, checkpoint: &str) -> R<Option<String>> {
        let v = self.call("tower_fault", dict! {"checkpoint" => enc(&A::Path(checkpoint.into()))})?;
        Ok(v.as_str().map(str::to_string))
    }
    fn set_log_engine_text(&mut self, on: bool) -> R<()> {
        self.call("log_engine_text", dict! {"on" => on}).map(|_| ())
    }
    fn install_stop(&mut self) -> R<i64> {
        let v = self.call("install_stop", Dict::new())?;
        crate::pyval::as_int(Some(&v)).ok_or_else(lost)
    }
    fn restore_stop(&mut self, old: &i64) -> R<()> {
        self.on("restore_stop", *old).map(|_| ())
    }
    fn draft_capture(&mut self, call: Call<i64>) -> R<i64> {
        self.make("DraftCapture", &call)
    }
    fn capture_mode(&mut self, capture: &i64) -> R<String> {
        let v = self.call("getattr_str", dict! {"obj" => *capture, "name" => "mode"})?;
        Ok(v.as_str().unwrap_or_default().to_string())
    }
    fn tokenizer(&mut self, call: Call<i64>) -> R<i64> {
        self.make("ModelTokenizer", &call)
    }
    fn serial_backend(&mut self, call: Call<i64>) -> R<i64> {
        self.make("EngineBackend", &call)
    }
    fn batched_backend(&mut self, call: Call<i64>) -> R<i64> {
        self.make("BatchedEngineBackend", &call)
    }
    fn set_attr(&mut self, obj: &i64, name: &str, value: Value) -> R<()> {
        self.call("setattr", dict! {"obj" => *obj, "name" => name, "value" => value}).map(|_| ())
    }
    fn vision_settings(&mut self, call: Call<i64>, family: &str) -> R<i64> {
        // family=HY4_VISION, GLM5NEXT_VISION, or QWEN_VISION (server.vision), after max_pixels as in main().
        let reference = vision_family_ref(family);
        let mut kwargs = vec![];
        for (k, v) in call.kwargs {
            if k == "checkpoint" {
                continue;
            }
            let after = k == "max_pixels";
            kwargs.push((k, v));
            if after {
                kwargs.push(("family".into(), A::V(Value::Dict(dict! {"__ref__" => reference}))));
            }
        }
        kwargs.push(("reorder_tool_results".into(), A::V(Value::Bool(vision_reorder_tool_results(family)))));
        self.make("VisionSettings", &Call { args: call.args, kwargs })
    }
    fn server_defaults(&mut self, defaults: &PyDefaults) -> R<i64> {
        self.defaults(defaults, true)
    }
    fn key_gate(&mut self, digest: [u8; 32]) -> R<i64> {
        self.make("KeyGate", &Call::new(vec![A::Bytes(digest.to_vec())]))
    }
    fn service(&mut self, call: Call<i64>) -> R<i64> {
        self.make("Service", &call)
    }
    fn handler_for(&mut self, service: &i64) -> R<i64> {
        self.make("handler_for", &Call::new(vec![A::Obj(*service)]))
    }
    fn bind_server(&mut self, host: Ip, port: i64, handler: &i64) -> R<i64> {
        // A test that patched bind_server gets its own function with the args of main(); else the body of bind_server:
        // the IPv6 class for an IPv6 address, ThreadingHTTPServer for IPv4 (the names at call time).
        if self.call("patched", dict! {"name" => "bind_server"})?.truthy() {
            let ip = A::V(Value::Dict(dict! {"__ip__" => host.to_string()}));
            return self.make("bind_server", &Call::new(vec![ip, A::int(port), A::Obj(*handler)]));
        }
        let class = match host {
            Ip::V6(_) => "Ipv6Server",
            Ip::V4(_) => "ThreadingHTTPServer",
        };
        let address = A::Tuple(vec![A::str(&host.to_string()), A::int(port)]);
        self.make(class, &Call::new(vec![address, A::Obj(*handler)]))
    }
    fn backend_fit(&mut self, backend: &i64) -> R<Option<MemoryFit>> {
        let v = self.on("backend_fit", *backend)?;
        let Value::Dict(d) = v else { return Ok(None) };
        let i = |k: &str| int_of(d.get(k));
        Ok(Some(MemoryFit {
            step: s(&d, "step"),
            requested_streams: i("requested_streams"),
            requested_context: i("requested_context"),
            requested_cache_mib: i("requested_cache_mib"),
            streams: i("streams"),
            context: i("context"),
            cache_mib: i("cache_mib"),
            free_bytes: i("free_bytes"),
            need_bytes: i("need_bytes"),
        }))
    }
    fn backend_output_sampling_ready(&mut self, backend: &i64) -> R<bool> {
        Ok(self.on("backend_output_sampling_ready", *backend)?.truthy())
    }
    fn memory_holders_now(&mut self, backend: &i64) -> R<Option<Vec<Holder>>> {
        let v = self.on("memory_holders_now", *backend)?;
        let Value::List(items) = v else { return Ok(None) };
        Ok(Some(
            items
                .iter()
                .filter_map(|h| {
                    let l = h.as_list()?;
                    Some(Holder {
                        pid: l.first()?.as_str()?.to_string(),
                        name: l.get(1)?.as_str()?.to_string(),
                        rss: crate::pyval::as_f64(l.get(2)).unwrap_or(0.0),
                        gtt: crate::pyval::as_f64(l.get(3)).unwrap_or(0.0),
                    })
                })
                .collect(),
        ))
    }
    fn session_facts(&mut self, backend: &i64) -> R<(Option<i64>, Option<i64>)> {
        let v = self.on("session_facts", *backend)?;
        let l = v.as_list().unwrap_or_default();
        let int = |x: Option<&Value>| match x {
            Some(Value::Int(i)) => Some(*i),
            _ => None,
        };
        Ok((int(l.first()), int(l.get(1))))
    }
    fn update_check(&mut self, version: &str, label: &str, disabled: bool) -> R<()> {
        self.call("update_check", dict! {"version" => version, "label" => label, "disabled" => disabled}).map(|_| ())
    }
    fn watch_target(&mut self, backend: &i64, server: &i64) -> Arc<dyn WatchTarget> {
        Arc::new(RpcWatch { backend: *backend, server: *server })
    }
    fn serve_forever(&mut self, server: &i64) -> R<()> {
        self.method(*server, "serve_forever")
    }
    fn server_close(&mut self, server: &i64) -> R<()> {
        self.method(*server, "server_close")
    }
    fn close(&mut self, obj: &i64) -> R<()> {
        self.method(*obj, "close")
    }
}

/// The watchdog's reads (startup.py WATCH), over the RPC socket from the watchdog thread.
struct RpcWatch {
    backend: i64,
    server: i64,
}

impl RpcWatch {
    fn read(&self, what: &str, seconds: f64) -> Result<Value, Fault> {
        let reply = crate::rpc::call(
            dict! {"op" => "startup", "what" => what, "backend" => self.backend, "server" => self.server, "seconds" => seconds},
        );
        if let Some(Value::List(f)) = reply.get("fault") {
            let text = |i: usize| f.get(i).and_then(Value::as_str).unwrap_or_default().to_string();
            return Err(Fault { kind: text(0), text: text(1) });
        }
        match reply.get("ok") {
            Some(v) => Ok(v.clone()),
            None => Err(Fault {
                kind: "RuntimeError".into(),
                text: format!("rust_parity: {}", crate::api::py_str(&Value::Dict(reply))),
            }),
        }
    }
}

impl WatchTarget for RpcWatch {
    fn fatal(&self) -> Result<Fatal, Fault> {
        let v = self.read("fatal", 0.0)?;
        let l = v.as_list().unwrap_or_default();
        Ok(Fatal {
            truthy: l.first().is_some_and(Value::truthy),
            text: l.get(1).and_then(Value::as_str).unwrap_or_default().to_string(),
            is_str: l.get(2).is_some_and(Value::truthy),
        })
    }
    fn ping_op(&self) -> Result<bool, Fault> {
        Ok(self.read("ping_op", 0.0)?.truthy())
    }
    fn awaiting(&self) -> Result<bool, Fault> {
        Ok(self.read("awaiting", 0.0)?.truthy())
    }
    fn process_state(&self) -> Result<Option<String>, Fault> {
        // proc_state(backend.process.pid): a pid that is not an int names no /proc file.
        Ok(match self.read("pid", 0.0)? {
            Value::Int(pid) => super::sd_notify::proc_state(pid),
            _ => None,
        })
    }
    fn last_event_at(&self) -> Result<f64, Fault> {
        let v = self.read("last_event_at", 0.0)?;
        crate::pyval::as_f64(Some(&v)).ok_or_else(|| Fault {
            kind: "TypeError".into(),
            text: "'>' not supported between instances of 'float' and the value of backend.last_event_at".into(),
        })
    }
    fn session_counts(&self) -> Result<(String, String), Fault> {
        let v = self.read("session_counts", 0.0)?;
        let l = v.as_list().unwrap_or_default();
        let text = |i: usize| l.get(i).and_then(Value::as_str).unwrap_or_default().to_string();
        Ok((text(0), text(1)))
    }
    fn exit_code(&self, seconds: f64) -> Option<i64> {
        match self.read("exit_code", seconds) {
            Ok(Value::Int(c)) => Some(c),
            _ => None,
        }
    }
    fn server_port(&self) -> Option<String> {
        match self.read("server_port", 0.0) {
            Ok(Value::Str(p)) => Some(p),
            _ => None,
        }
    }
    fn http_alive_at(&self) -> Result<Option<f64>, Fault> {
        let v = self.read("http_alive_at", 0.0)?;
        Ok(crate::pyval::as_f64(Some(&v)))
    }
    fn shutdown(&self) -> Result<(), Fault> {
        self.read("shutdown", 0.0).map(|_| ())
    }
}

/// The control op "main": run main() with the facts of the test process (argv, environment, working folder, pid,
/// uid, repository root, argparse prog, terminal width). The reply says how main() ended.
pub fn main(op: &Dict, reader: &mut BufReader<UnixStream>, writer: &mut UnixStream) -> Dict {
    let env = match op.get("env") {
        Some(Value::Dict(d)) => d.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect(),
        _ => HashMap::new(),
    };
    let mut startup = RpcStartup { reader, writer, info: op.clone(), env, dead: false };
    let flow = super::run::main(&mut startup);
    let done = match flow {
        Flow::Return(code) => dict! {"return" => code as i64},
        Flow::Exit(code) => dict! {"exit" => code as i64},
        Flow::Raise(r) => match r.handle {
            Some(h) => dict! {"raise" => h},
            None => dict! {"raise_new" => Value::List(vec![Value::str(r.kind), Value::str(r.text)])},
        },
    };
    dict! {"done" => Value::Dict(done)}
}

fn vision_family_ref(family: &str) -> &'static str {
    match family {
        "hy4" => "HY4_VISION",
        "glm5next" => "GLM5NEXT_VISION",
        "nemochonk" => "NEMOCHONK_VISION",
        "deepseekv41" => "DEEPSEEKV41_VISION",
        _ => "QWEN_VISION",
    }
}

fn vision_reorder_tool_results(family: &str) -> bool {
    matches!(family, "qwen" | "glm5next" | "deepseekv41" | "nemochonk")
}

#[cfg(test)]
mod tests {
    use super::{vision_family_ref, vision_reorder_tool_results};

    #[test]
    fn rpc_vision_family_matches_native_startup() {
        assert_eq!(vision_family_ref("hy4"), "HY4_VISION");
        assert_eq!(vision_family_ref("glm5next"), "GLM5NEXT_VISION");
        assert_eq!(vision_family_ref("nemochonk"), "NEMOCHONK_VISION");
        assert_eq!(vision_family_ref("deepseekv41"), "DEEPSEEKV41_VISION");
        assert_eq!(vision_family_ref("qwen"), "QWEN_VISION");
        assert_eq!(vision_family_ref("flashnext"), "QWEN_VISION");
        assert!(vision_reorder_tool_results("qwen"));
        assert!(vision_reorder_tool_results("glm5next"));
        assert!(vision_reorder_tool_results("nemochonk"));
        assert!(vision_reorder_tool_results("deepseekv41"));
        assert!(!vision_reorder_tool_results("flashnext"));
        assert!(!vision_reorder_tool_results("hy4"));
    }
}
