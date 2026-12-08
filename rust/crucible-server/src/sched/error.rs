//! The exceptions of the backends: engine_messages.ProtocolError, AdmissionRefused, ValueError, ApiError, OSError.
use crate::error::{ApiError, Fail};

#[derive(Clone, Debug)]
pub enum SchedError {
    /// server/engine_messages.py: ProtocolError (a RuntimeError with a fixed server text)
    Protocol(String),
    /// server/engine_messages.py: AdmissionRefused (the engine refused memory admission before ready)
    AdmissionRefused(String),
    /// ValueError: a constructor argument out of range (its fixed text)
    Value(String),
    /// server/api.py: ApiError (submit refusals)
    Api(ApiError),
    /// OSError and its subclasses: the Python type name (BrokenPipeError, ...) and the error text
    Os { kind: &'static str, text: String },
    /// Any other exception: its Python type name and the code place (metrics.code_frames stands in)
    Other { kind: String, at: String },
}

pub type SchedResult<T> = Result<T, SchedError>;

impl SchedError {
    pub fn protocol(text: &str) -> SchedError {
        SchedError::Protocol(text.to_string())
    }

    pub fn value(text: impl Into<String>) -> SchedError {
        SchedError::Value(text.into())
    }

    /// type(error).__name__
    pub fn type_name(&self) -> &str {
        match self {
            SchedError::Protocol(_) => "ProtocolError",
            SchedError::AdmissionRefused(_) => "AdmissionRefused",
            SchedError::Value(_) => "ValueError",
            SchedError::Api(_) => "ApiError",
            SchedError::Os { kind, .. } => kind,
            SchedError::Other { kind, .. } => kind,
        }
    }

    /// isinstance(error, RuntimeError): ProtocolError and AdmissionRefused.
    pub fn is_runtime_error(&self) -> bool {
        matches!(self, SchedError::Protocol(_) | SchedError::AdmissionRefused(_))
    }

    /// str(error)
    pub fn text(&self) -> String {
        match self {
            SchedError::Protocol(t) | SchedError::AdmissionRefused(t) | SchedError::Value(t) => t.clone(),
            SchedError::Api(e) => e.message.clone(),
            SchedError::Os { text, .. } => text.clone(),
            SchedError::Other { at, .. } => at.clone(),
        }
    }
}

impl std::fmt::Display for SchedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.type_name(), self.text())
    }
}

/// The Python name of an OSError subclass for an io::Error.
pub fn os_kind(error: &std::io::Error) -> &'static str {
    use std::io::ErrorKind as K;
    match error.kind() {
        K::BrokenPipe => "BrokenPipeError",
        K::ConnectionReset => "ConnectionResetError",
        K::ConnectionAborted => "ConnectionAbortedError",
        K::TimedOut => "TimeoutError",
        K::Interrupted => "InterruptedError",
        K::PermissionDenied => "PermissionError",
        K::NotFound => "FileNotFoundError",
        _ => "OSError",
    }
}

impl From<std::io::Error> for SchedError {
    fn from(error: std::io::Error) -> SchedError {
        SchedError::Os { kind: os_kind(&error), text: error.to_string() }
    }
}

impl From<ApiError> for SchedError {
    fn from(error: ApiError) -> SchedError {
        SchedError::Api(error)
    }
}

impl From<SchedError> for Fail {
    /// The HTTP layer sees an ApiError as itself and any other exception as an unexpected one (its last resort).
    fn from(error: SchedError) -> Fail {
        match error {
            SchedError::Api(e) => Fail::Api(e),
            SchedError::Other { kind, at } => Fail::Unexpected { kind, at, handle: 0 },
            other => Fail::Unexpected { kind: other.type_name().to_string(), at: other.text(), handle: 0 },
        }
    }
}
