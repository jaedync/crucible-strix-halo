//! Typed access to one JSON object of a configuration. An unknown type or value is an error.
use super::Error;
use crate::{Dict, Value};
use std::collections::BTreeSet;

/// Reads the fields of one object and remembers the names that it was asked for. The names in one list are aliases of
/// one field: each alias that is present must hold the same value. A null is the same as an absent field.
pub(super) struct Fields<'a> {
    object: &'a Dict,
    path: &'static str,
    asked: BTreeSet<&'static str>,
}

impl<'a> Fields<'a> {
    pub fn new(value: &'a Value, path: &'static str) -> Result<Self, Error> {
        let object =
            value.as_dict().ok_or_else(|| Error::invalid("config", format_args!("{path} is not an object")))?;
        Ok(Self { object, path, asked: BTreeSet::new() })
    }

    pub fn find(&mut self, names: &[&'static str]) -> Result<Option<&'a Value>, Error> {
        self.ignore(names);
        let object = self.object;
        let mut present =
            names.iter().filter_map(|name| Some((*name, object.get(*name).filter(|value| !value.is_null())?)));
        let Some((first_name, first)) = present.next() else { return Ok(None) };
        match present.find(|(_, value)| !identical(first, value)) {
            Some((name, _)) => Err(self.refusal(name, format_args!("is not equal to its alias {first_name}"))),
            None => Ok(Some(first)),
        }
    }

    pub fn require(&mut self, names: &[&'static str]) -> Result<&'a Value, Error> {
        self.find(names)?.ok_or_else(|| self.refusal(names[0], "is missing"))
    }

    /// An integer that also fits the 32-bit signed fields of the C++ descriptor.
    pub fn int(&mut self, names: &[&'static str]) -> Result<u32, Error> {
        let value = self.require(names)?;
        self.to_int(value, names[0])
    }

    pub fn ints(&mut self, names: &[&'static str]) -> Result<Vec<u32>, Error> {
        let items = self.require(names)?.as_list().ok_or_else(|| self.refusal(names[0], "is not an array"))?;
        items.iter().map(|item| self.to_int(item, names[0])).collect()
    }

    pub fn real(&mut self, name: &'static str) -> Result<f32, Error> {
        let wide = match self.require(&[name])? {
            Value::Int(value) => *value as f64,
            Value::Big(digits) => digits.parse().unwrap_or(f64::NAN),
            Value::Float(value) => *value,
            _ => f64::NAN,
        };
        let value = wide as f32;
        // A small value that turns into zero is out of range in the same way as a large one.
        if value.is_finite() && (value != 0.0 || wide == 0.0) {
            return Ok(value);
        }
        Err(self.refusal(name, "is not a finite FP32 number"))
    }

    pub fn boolean(&mut self, name: &'static str) -> Result<bool, Error> {
        match self.require(&[name])? {
            Value::Bool(value) => Ok(*value),
            _ => Err(self.refusal(name, "is not true or false")),
        }
    }

    pub fn require_text(&mut self, name: &'static str, want: &str) -> Result<(), Error> {
        if self.require(&[name])?.as_str() == Some(want) {
            return Ok(());
        }
        Err(self.refusal(name, format_args!("must be {want}")))
    }

    pub fn require_true(&mut self, name: &'static str) -> Result<(), Error> {
        if self.boolean(name)? {
            return Ok(());
        }
        Err(self.refusal(name, "must be true"))
    }

    pub fn require_int(&mut self, name: &'static str, want: u32) -> Result<(), Error> {
        if self.int(&[name])? == want {
            return Ok(());
        }
        Err(self.refusal(name, format_args!("must be {want}")))
    }

    /// A field that a checkpoint may leave out has one supported value.
    pub fn allow_only_int(&mut self, name: &'static str, want: u32) -> Result<(), Error> {
        match self.find(&[name])? {
            Some(_) => self.require_int(name, want),
            None => Ok(()),
        }
    }

    pub fn allow_only_text(&mut self, name: &'static str, want: &str) -> Result<(), Error> {
        match self.find(&[name])? {
            Some(_) => self.require_text(name, want),
            None => Ok(()),
        }
    }

    /// Marks names as known without a check of their values.
    pub fn ignore(&mut self, names: &[&'static str]) {
        self.asked.extend(names);
    }

    pub fn unread_names(&self) -> Vec<String> {
        self.object.keys().filter(|key| !self.asked.contains(key.as_str())).map(|key| self.full_name(key)).collect()
    }

    pub fn refuse_unread(&self) -> Result<(), Error> {
        match self.unread_names().first() {
            Some(name) => Err(Error::invalid("config", format_args!("{name} is not a known field"))),
            None => Ok(()),
        }
    }

    pub fn refusal(&self, name: &str, why: impl std::fmt::Display) -> Error {
        Error::invalid("config", format_args!("{} {why}", self.full_name(name)))
    }

    fn full_name(&self, name: &str) -> String {
        if self.path.is_empty() {
            name.into()
        } else {
            format!("{}.{name}", self.path)
        }
    }

    fn to_int(&self, value: &Value, name: &str) -> Result<u32, Error> {
        match value {
            Value::Int(value @ 0..=0x7fff_ffff) => Ok(*value as u32),
            _ => Err(self.refusal(name, format_args!("is not an integer in 0..{}", i32::MAX))),
        }
    }
}

/// The same value of the same type: 1, 1.0 and true are three values here, and Python's == makes them one. The keys of
/// an object have no order.
pub(super) fn identical(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::Float(a), Value::Float(b)) => a == b,
        (Value::Big(a), Value::Big(b)) | (Value::Str(a), Value::Str(b)) => a == b,
        (Value::List(a), Value::List(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| identical(a, b)),
        (Value::Dict(a), Value::Dict(b)) => {
            a.len() == b.len() && a.iter().all(|(key, a)| b.get(key).is_some_and(|b| identical(a, b)))
        }
        _ => false,
    }
}
