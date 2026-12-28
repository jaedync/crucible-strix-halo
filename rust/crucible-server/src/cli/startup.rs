//! The collaborators of server/__main__.py main(), behind one trait: what main() builds (tokenizer, backend, Service,
//! HTTP server, draft capture, key gate, vision settings, defaults), calls (serve_forever, close, signal.signal,
//! memory_fit, update_check) and reads (argv, environment, terminal width, pid, working folder).
//!
//! Two implementations: native.rs (the product) and rpc_startup.rs (the parity tests: each call is the patched
//! Python name in the test process, at call time).
use super::memory_fit::{Holder, MemoryFit};
use super::sd_notify::{LogFn, WatchTarget};
use crucible_chat::Value;
use std::path::PathBuf;
use std::sync::Arc;

/// The class of an exception that a collaborator raised, as main()'s except clauses test it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    KeyboardInterrupt,
    /// engine_messages.AdmissionRefused
    AdmissionRefused,
    /// another Exception
    Exception,
    /// a BaseException that is not an Exception (SystemExit, a test's own class): no except clause takes it
    BaseException,
}

/// An exception of a collaborator call: main() prints it, or lets it go up (Flow::Raise).
#[derive(Clone, Debug, PartialEq)]
pub struct Raised {
    pub class: Class,
    /// type(error).__name__
    pub kind: String,
    /// str(error)
    pub text: String,
    /// isinstance(error, (OSError, ValueError, RuntimeError)): the draft capture clause
    pub capture_error: bool,
    /// The Python object (RPC), to raise the same exception again.
    pub handle: Option<i64>,
}

impl Raised {
    /// A native failure: an Exception with this type name and text.
    pub fn native(kind: &str, text: impl Into<String>) -> Raised {
        Raised {
            class: Class::Exception,
            kind: kind.into(),
            text: text.into(),
            capture_error: matches!(kind, "OSError" | "ValueError" | "RuntimeError"),
            handle: None,
        }
    }
}

/// How main() ends.
#[derive(Clone, Debug, PartialEq)]
pub enum Flow {
    /// return n
    Return(i32),
    /// sys.exit(n): argparse, parser.error
    Exit(i32),
    /// An exception goes up out of main().
    Raise(Raised),
}

/// One argument of a collaborator call, with the Python type that main() passes.
#[derive(Clone, Debug)]
pub enum A<O> {
    V(Value),
    /// pathlib.Path(text)
    Path(String),
    Tuple(Vec<A<O>>),
    /// an object that a collaborator made
    Obj(O),
    Bytes(Vec<u8>),
}

impl<O> A<O> {
    pub fn str(s: &str) -> A<O> {
        A::V(Value::str(s))
    }
    pub fn int(i: i64) -> A<O> {
        A::V(Value::Int(i))
    }
    pub fn opt_int(i: Option<i64>) -> A<O> {
        A::V(i.map(Value::Int).unwrap_or(Value::Null))
    }
    pub fn bool(b: bool) -> A<O> {
        A::V(Value::Bool(b))
    }
    pub fn none() -> A<O> {
        A::V(Value::Null)
    }
    pub fn strs(items: &[String]) -> A<O> {
        A::Tuple(items.iter().map(|s| A::str(s)).collect())
    }
}

/// A call: positional and keyword arguments in the order of the Python call.
#[derive(Clone, Debug)]
pub struct Call<O> {
    pub args: Vec<A<O>>,
    pub kwargs: Vec<(String, A<O>)>,
}

impl<O: Clone> Call<O> {
    pub fn new(args: Vec<A<O>>) -> Call<O> {
        Call { args, kwargs: vec![] }
    }
    pub fn kw(mut self, name: &str, value: A<O>) -> Call<O> {
        self.kwargs.push((name.into(), value));
        self
    }
    pub fn get(&self, name: &str) -> Option<&A<O>> {
        self.kwargs.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }
}

/// Where a text goes: sys.stdout or sys.stderr.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    Stdout,
    Stderr,
}

pub type R<T> = Result<T, Raised>;

/// The process and the collaborators of main().
pub trait Startup {
    /// An object that a collaborator made (a Python handle, or a native object).
    type Obj: Clone + Send + Sync + 'static;

    /// sys.argv
    fn argv(&self) -> Vec<String>;
    /// argparse's default prog (_prog_name)
    fn prog(&self) -> String;
    /// shutil.get_terminal_size().columns
    fn columns(&self) -> usize;
    /// os.getpid()
    fn pid(&self) -> i64;
    /// os.getcwd()
    fn cwd(&self) -> PathBuf;
    /// os.geteuid()
    fn uid(&self) -> u32;
    /// The repository root (server/version.py ROOT; build/engine is below it).
    fn root(&self) -> PathBuf;
    /// os.environ.get(name)
    fn env(&self, name: &str) -> Option<String>;
    /// Raw OS value of an environment variable (preserves non-UTF-8 bytes for path checks).
    fn env_os(&self, name: &str) -> Option<std::ffi::OsString> {
        self.env(name).map(std::ffi::OsString::from)
    }
    /// os.environ.pop(name, None)
    fn env_pop(&mut self, name: &str) -> Option<String>;
    /// os.environ[name] = value
    fn env_set(&mut self, name: &str, value: &str);
    /// print(text, file=...) with flush
    fn write(&mut self, stream: Stream, text: &str);
    /// True when stderr is an interactive terminal (default false for tests and RPC parity).
    fn stderr_is_tty(&self) -> bool {
        false
    }
    /// Interactive stderr terminal column width when known (default None).
    fn stderr_columns(&self) -> Option<usize> {
        None
    }
    /// A stderr line writer that other threads may use (the notifier and the watchdog).
    fn log(&self) -> LogFn;

    /// Host UMA memory facts for startup admission and vision fit checks (defaults to live `/proc` + `/sys` probe).
    fn host_memory(&self) -> Option<super::uma_fit::HostMemory> {
        Some(super::uma_fit::probe_host(std::path::Path::new("/proc"), std::path::Path::new("/sys")))
    }

    /// api_key.CONTAINER_MARKERS
    fn container_markers(&mut self) -> Vec<String>;
    /// vision.tower_fault(checkpoint)
    fn tower_fault(&mut self, checkpoint: &str) -> R<Option<String>>;
    /// metrics.LOG_ENGINE_TEXT = on
    fn set_log_engine_text(&mut self, on: bool) -> R<()>;
    /// old = signal.signal(SIGTERM, stop), signal.signal(SIGINT, stop)
    fn install_stop(&mut self) -> R<Self::Obj>;
    /// signal.signal(SIGTERM, old[0]); signal.signal(SIGINT, old[1])
    fn restore_stop(&mut self, old: &Self::Obj) -> R<()>;
    /// draft_capture.DraftCapture(directory, mode=..., max_bytes=..., draft_stats=...)
    fn draft_capture(&mut self, call: Call<Self::Obj>) -> R<Self::Obj>;
    /// capture.mode
    fn capture_mode(&mut self, capture: &Self::Obj) -> R<String>;
    /// ModelTokenizer(checkpoint, content_special_tokens=...)
    fn tokenizer(&mut self, call: Call<Self::Obj>) -> R<Self::Obj>;
    /// EngineBackend(engine, checkpoint, ctx, cache, prefill, engine_options=..., lookup=...)
    fn serial_backend(&mut self, call: Call<Self::Obj>) -> R<Self::Obj>;
    /// batch_backend.BatchedEngineBackend(engine, checkpoint, ctx, streams=..., ...)
    fn batched_backend(&mut self, call: Call<Self::Obj>) -> R<Self::Obj>;
    /// Record whether the user passed `--engine` explicitly on the CLI (before defaults are filled).
    fn set_engine_explicit(&mut self, _explicit: bool) {}
    /// obj.name = value (backend.draft_detail, backend.ping_idle_seconds, server.daemon_threads)
    fn set_attr(&mut self, obj: &Self::Obj, name: &str, value: Value) -> R<()>;
    /// vision.VisionSettings(max_image_tokens=..., max_pixels=..., family=..., max_images=..., max_image_bytes=...);
    /// family is "hy4", "qwen", "glm5next" or "flashnext".
    fn vision_settings(&mut self, call: Call<Self::Obj>, family: &str) -> R<Self::Obj>;
    /// api.ServerDefaults(**fields) of checked fields
    fn server_defaults(&mut self, defaults: &super::defaults::PyDefaults) -> R<Self::Obj>;
    /// api_key.KeyGate(digest)
    fn key_gate(&mut self, digest: [u8; 32]) -> R<Self::Obj>;
    /// Service(backend, tokenizer, model_id, **options)
    fn service(&mut self, call: Call<Self::Obj>) -> R<Self::Obj>;
    /// Attach startup identity metadata to the service for `GET /v1/identity`.
    fn set_identity(
        &mut self,
        _service: &Self::Obj,
        _checkpoint: &str,
        _load_seconds: f64,
        _runtime_flags: Value,
    ) -> R<()> {
        Ok(())
    }
    /// The model IDs that the service lists at /v1/models, for the ready lines.
    fn advertised_models(&mut self, _service: &Self::Obj) -> R<Vec<String>> {
        Ok(vec![])
    }
    /// handler_for(service)
    fn handler_for(&mut self, service: &Self::Obj) -> R<Self::Obj>;
    /// bind_server(host, port, handler)
    fn bind_server(&mut self, host: super::ip::Ip, port: i64, handler: &Self::Obj) -> R<Self::Obj>;
    /// memory_fit.backend_fit(backend)
    fn backend_fit(&mut self, backend: &Self::Obj) -> R<Option<MemoryFit>>;
    fn backend_vocab(&mut self, _backend: &Self::Obj) -> R<i64> {
        Ok(crate::api::VOCAB)
    }
    /// getattr(backend, "output_sampling_ready", False)
    fn backend_output_sampling_ready(&mut self, _backend: &Self::Obj) -> R<bool> {
        Ok(false)
    }
    /// memory_fit.memory_holders_now(exclude={os.getpid(), backend.process.pid})
    fn memory_holders_now(&mut self, backend: &Self::Obj) -> R<Option<Vec<Holder>>>;
    /// memory_fit.sessions_line's reads: (counts()[1] when an int, backend.context when an int)
    fn session_facts(&mut self, backend: &Self::Obj) -> R<(Option<i64>, Option<i64>)>;
    /// update_check.start(version, label=..., disabled=...)
    fn update_check(&mut self, version: &str, label: &str, disabled: bool) -> R<()>;
    /// What the watchdog reads of the backend and the server.
    fn watch_target(&mut self, backend: &Self::Obj, server: &Self::Obj) -> Arc<dyn WatchTarget>;
    /// server.serve_forever()
    fn serve_forever(&mut self, server: &Self::Obj) -> R<()>;
    /// server.server_close()
    fn server_close(&mut self, server: &Self::Obj) -> R<()>;
    /// capture.close() and backend.close()
    fn close(&mut self, obj: &Self::Obj) -> R<()>;
}
