//! Typed access to one JSON object of a configuration. An unknown type or value is an error.
use super::json::{is_in_range, Json};
use super::Error;
use indexmap::IndexMap;
use std::collections::BTreeSet;

/// Reads the fields of one object and remembers the names that it was asked for. A null is the same as an absent field.
pub(super) struct Fields<'a> {
    object: &'a IndexMap<String, Json<'a>>,
    path: &'static str,
    asked: BTreeSet<&'static str>,
}

impl<'a> Fields<'a> {
    pub fn new(value: &'a Json<'a>, path: &'static str) -> Result<Self, Error> {
        match value {
            Json::Object(object) => Ok(Self { object, path, asked: BTreeSet::new() }),
            _ => Err(Error::invalid("config", format_args!("{path} is not an object"))),
        }
    }

    pub fn find(&mut self, name: &'static str) -> Result<Option<&'a Json<'a>>, Error> {
        Ok(self.find_alias(&[name])?.map(|(_, value)| value))
    }

    pub fn require(&mut self, name: &'static str) -> Result<&'a Json<'a>, Error> {
        Ok(self.require_alias(&[name])?.1)
    }

    /// The names are aliases of one field: each one that is present must hold the same value. Gives the first of them.
    fn find_alias(&mut self, names: &[&'static str]) -> Result<Option<(&'static str, &'a Json<'a>)>, Error> {
        self.ignore(names);
        let object = self.object;
        let mut present =
            names.iter().filter_map(|name| Some((*name, object.get(*name).filter(|value| **value != Json::Null)?)));
        let Some((first_name, first)) = present.next() else { return Ok(None) };
        match present.find(|(_, value)| *value != first) {
            Some((name, _)) => Err(self.refusal(name, format_args!("is not equal to its alias {first_name}"))),
            None => Ok(Some((first_name, first))),
        }
    }

    fn require_alias(&mut self, names: &[&'static str]) -> Result<(&'static str, &'a Json<'a>), Error> {
        self.find_alias(names)?.ok_or_else(|| self.refusal(names[0], "is missing"))
    }

    /// An integer that also fits the 32-bit signed fields of the C++ descriptor.
    pub fn int(&mut self, names: &[&'static str]) -> Result<u32, Error> {
        let (name, value) = self.require_alias(names)?;
        self.to_int(value, name)
    }

    pub fn positive_int(&mut self, names: &[&'static str]) -> Result<u32, Error> {
        let (name, value) = self.require_alias(names)?;
        match self.to_int(value, name)? {
            0 => Err(self.refusal(name, "must be positive")),
            value => Ok(value),
        }
    }

    pub fn ints(&mut self, names: &[&'static str]) -> Result<Vec<u32>, Error> {
        match self.require_alias(names)? {
            (name, Json::List(items)) => items.iter().map(|item| self.to_int(item, name)).collect(),
            (name, _) => Err(self.refusal(name, "is not an array")),
        }
    }

    pub fn real(&mut self, name: &'static str) -> Result<f32, Error> {
        if let Json::Number(digits) = self.require(name)? {
            if let Some(value) = digits.parse().ok().filter(|value: &f32| is_in_range(digits, (*value).into())) {
                return Ok(value);
            }
        }
        Err(self.refusal(name, "is not a finite FP32 number"))
    }

    pub fn boolean(&mut self, name: &'static str) -> Result<bool, Error> {
        match self.require(name)? {
            Json::Bool(value) => Ok(*value),
            _ => Err(self.refusal(name, "is not true or false")),
        }
    }

    pub fn require_text(&mut self, name: &'static str, want: &str) -> Result<(), Error> {
        match self.require(name)? {
            Json::Text(text) if text == want => Ok(()),
            _ => Err(self.refusal(name, format_args!("must be {want}"))),
        }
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
        match self.find(name)? {
            Some(_) => self.require_int(name, want),
            None => Ok(()),
        }
    }

    pub fn allow_only_text(&mut self, name: &'static str, want: &str) -> Result<(), Error> {
        match self.find(name)? {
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

    fn to_int(&self, value: &Json, name: &str) -> Result<u32, Error> {
        let parsed = match value {
            Json::Number(digits) => digits.parse::<i32>().ok().and_then(|value| value.try_into().ok()),
            _ => None,
        };
        parsed.ok_or_else(|| self.refusal(name, format_args!("is not an integer in 0..{}", i32::MAX)))
    }
}
