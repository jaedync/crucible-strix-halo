//! Chat templates, tokenizers and output parsers of the Crucible server, ported from server/ (Pillar 2 M1).
//!
//! The Python server is the reference: every function here gives the same bytes and token IDs as its Python
//! original (tests/parity.rs replays the recorded Python fixtures and the Qwen4 eval set). The Python names stay in
//! the docs so a reader can find the original.

pub mod content;
pub mod deepseekv41;
pub mod exact_cache;
mod fold_hasher;
pub mod fs_bounded;
pub mod glm5next;
pub mod inkling2;
mod json_scan;
pub mod kimi_k3;
pub mod muse_glimmer;
pub mod nemochonk;
pub mod parallel;
#[cfg(test)]
mod properties;
pub mod pyjson;
pub mod pystr;
pub mod qwen4;
pub mod reply_marks;
pub mod segment_text;
pub mod surrogates;
pub mod template;
mod template_collections;
mod template_format;
mod template_guards;
pub mod thinking;
pub mod tiktoken;
pub mod tokenizer;
pub mod tools;
pub mod value;

pub use tokenizers;
pub use value::{Dict, Value};

/// A failure, by the Python exception class that the original raises.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// ValueError: a request value that the protocol does not take (HTTP 400 in the server).
    Value(String),
    /// TypeError, AttributeError or KeyError: a value of the wrong type where the original reads a field.
    Type(String),
    /// The tokenizer files or the tokenizer itself.
    Tokenizer(String),
    /// A template that fails to parse or render (jinja2 TemplateError, or raise_exception in the template).
    Template(String),
}

impl Error {
    pub fn io(path: &std::path::Path, error: std::io::Error) -> Error {
        Error::Tokenizer(format!("{}: {error}", path.display()))
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Value(m) => write!(f, "ValueError: {m}"),
            Error::Type(m) => write!(f, "TypeError: {m}"),
            Error::Tokenizer(m) => write!(f, "tokenizer: {m}"),
            Error::Template(m) => write!(f, "template: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
