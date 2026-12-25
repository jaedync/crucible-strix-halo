//! ApiError (server/api.py) and the other ways a request ends early.
use crucible_chat::Value;

/// server/api.py ApiError, with api_key.AuthError's kind and an error's extra response headers.
#[derive(Clone, Debug)]
pub struct ApiError {
    pub message: String,
    pub param: Option<String>,
    pub status: u16,
    /// Machine-readable error code (serialized in OpenAI error bodies and logged in metrics.client_error_line).
    pub code: Option<String>,
    pub counts: Option<Value>,
    /// AuthError: "authentication_error" (the body then has the Anthropic form too).
    pub kind: Option<String>,
    pub headers: Vec<(String, String)>,
}

impl ApiError {
    pub fn new(message: impl Into<String>) -> ApiError {
        ApiError {
            message: message.into(),
            param: None,
            status: 400,
            code: None,
            counts: None,
            kind: None,
            headers: vec![],
        }
    }

    pub fn param(message: impl Into<String>, param: &str) -> ApiError {
        ApiError { param: Some(param.to_string()), ..ApiError::new(message) }
    }

    pub fn status(message: impl Into<String>, status: u16) -> ApiError {
        ApiError { status, ..ApiError::new(message) }
    }

    pub fn with_status(mut self, status: u16) -> ApiError {
        self.status = status;
        self
    }

    pub fn with_code(mut self, code: &str) -> ApiError {
        self.code = Some(code.to_string());
        self
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// How a request ends early: an ApiError, a client that left (BrokenPipeError, ConnectionResetError, TimeoutError),
/// or an exception that the Python handler catches only in its last resort.
#[derive(Clone, Debug)]
pub enum Fail {
    Api(ApiError),
    Gone(&'static str),
    /// An unexpected exception: its Python type name and its last code locations ("file:line:function" joined by
    /// " > ", empty when they are unknown). The handler logs both; the locations never hold request content.
    /// handle: the exception object in the test process (test seam only), 0 for a Rust fault.
    Unexpected {
        kind: String,
        at: String,
        handle: i64,
    },
}

impl Fail {
    /// A Rust fault. The location is the caller's source line; the label is for Debug output only, so no text that
    /// could quote a request reaches the log line.
    #[track_caller]
    pub fn unexpected(kind: &str, label: &str) -> Fail {
        let place = std::panic::Location::caller();
        let file = place.file().rsplit('/').next().unwrap_or(place.file());
        let _ = label;
        Fail::Unexpected { kind: kind.to_string(), at: format!("{file}:{}:rust", place.line()), handle: 0 }
    }
}

impl From<ApiError> for Fail {
    fn from(e: ApiError) -> Fail {
        Fail::Api(e)
    }
}

pub type Res<T> = Result<T, Fail>;
