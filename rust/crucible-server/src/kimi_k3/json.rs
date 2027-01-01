//! JSON for the configuration reader. A number stays the text of the file, as in the C++ reader, so it is rounded once: to
//! the type of its field. The values of crate::Value have no such text.
use super::Error;
use crate::Value;
use crucible_chat::pyjson::loads;
use crucible_chat::surrogates::Scope;
use indexmap::IndexMap;

/// The level of the deepest value. The root is at level 0.
const MAX_DEPTH: usize = 32;

/// Two values are equal when they have the same type and content: 1, 1.0 and true are three values. The keys of an object
/// have no order.
#[derive(Debug, PartialEq)]
pub(super) enum Json<'a> {
    Null,
    Bool(bool),
    Number(&'a str),
    Text(String),
    List(Vec<Json<'a>>),
    Object(IndexMap<String, Json<'a>>),
}

pub(super) fn parse(text: &str) -> Result<Json<'_>, Error> {
    // A lone surrogate is an error here, also in a thread that serves a request and keeps them.
    let _scope = Scope::request();
    let mut reader = Reader { text, rest: text };
    let value = reader.value(0)?;
    reader.skip_space();
    if reader.rest.is_empty() {
        Ok(value)
    } else {
        Err(reader.error("there is text after the value"))
    }
}

/// True when `value` is a rounding of `digits` that is in range. A small number that turns into zero is out of range in the
/// same way as a large one that turns into infinity.
pub(super) fn is_in_range(digits: &str, value: f64) -> bool {
    let is_zero = || digits.bytes().take_while(|byte| !matches!(byte, b'e' | b'E')).all(|b| !matches!(b, b'1'..=b'9'));
    value.is_finite() && (value != 0.0 || is_zero())
}

struct Reader<'a> {
    text: &'a str,
    rest: &'a str,
}

impl<'a> Reader<'a> {
    fn value(&mut self, depth: usize) -> Result<Json<'a>, Error> {
        if depth > MAX_DEPTH {
            return Err(self.error(format_args!("there are more than {MAX_DEPTH} levels")));
        }
        if self.take("{") {
            return self.object(depth);
        }
        if self.take("[") {
            let mut items = Vec::new();
            self.each_item("]", |reader| {
                items.push(reader.value(depth + 1)?);
                Ok(())
            })?;
            return Ok(Json::List(items));
        }
        for (word, value) in [("null", Json::Null), ("true", Json::Bool(true)), ("false", Json::Bool(false))] {
            if self.take(word) {
                return Ok(value);
            }
        }
        if self.rest.starts_with('"') {
            return self.string().map(Json::Text);
        }
        self.number().map(Json::Number)
    }

    fn object(&mut self, depth: usize) -> Result<Json<'a>, Error> {
        let mut fields = IndexMap::new();
        self.each_item("}", |reader| {
            let key = reader.string()?;
            if fields.contains_key(&key) {
                return Err(reader.error(format_args!("the key {key} is listed twice")));
            }
            if !reader.take(":") {
                return Err(reader.error("a colon is missing"));
            }
            fields.insert(key, reader.value(depth + 1)?);
            Ok(())
        })?;
        Ok(Json::Object(fields))
    }

    fn each_item(&mut self, close: &str, mut item: impl FnMut(&mut Self) -> Result<(), Error>) -> Result<(), Error> {
        if self.take(close) {
            return Ok(());
        }
        loop {
            item(self)?;
            if self.take(close) {
                return Ok(());
            }
            if !self.take(",") {
                return Err(self.error(format_args!("a comma or {close} is missing")));
            }
        }
    }

    fn string(&mut self) -> Result<String, Error> {
        self.skip_space();
        let mut escaped = false;
        let end = self.rest.strip_prefix('"').and_then(|inner| {
            inner.find(|c| {
                let closes = c == '"' && !escaped;
                escaped = c == '\\' && !escaped;
                closes
            })
        });
        let Some(end) = end else { return Err(self.error("a string is missing or has no end")) };
        let (token, rest) = self.rest.split_at(end + 2); // with the two quotes
        match loads(token) {
            Ok(Value::Str(text)) => {
                self.rest = rest;
                Ok(text)
            }
            other => Err(self.error(format_args!("bad string: {other:?}"))),
        }
    }

    fn number(&mut self) -> Result<&'a str, Error> {
        let is_part = |c: char| c.is_ascii_digit() || matches!(c, '+' | '-' | '.' | 'e' | 'E');
        let end = self.rest.find(|c| !is_part(c)).unwrap_or(self.rest.len());
        let (token, rest) = self.rest.split_at(end);
        if let Err(why) = loads(token) {
            return Err(self.error(format_args!("bad value: {why}")));
        }
        if !token.parse().is_ok_and(|value| is_in_range(token, value)) {
            return Err(self.error(format_args!("the number {token} is not in the range of FP64")));
        }
        self.rest = rest;
        Ok(token)
    }

    fn take(&mut self, token: &str) -> bool {
        self.skip_space();
        let rest = self.rest.strip_prefix(token);
        self.rest = rest.unwrap_or(self.rest);
        rest.is_some()
    }

    fn skip_space(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\t', '\n', '\r']);
    }

    fn error(&self, why: impl std::fmt::Display) -> Error {
        Error::Json(format!("{why} at byte {}", self.text.len() - self.rest.len()))
    }
}
