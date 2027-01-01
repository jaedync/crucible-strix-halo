use super::{json_type, strict_value};
use crate::tools::{
    malformed, new_call_id,
    output::{self, ToolRequest},
    schema::{self, WorkBudget},
    ToolError, ToolResult, EMPTY_DICT,
};
use crate::{Dict, Value};
use std::collections::HashMap;

// Match the server's maximum even when no grammar constrains sampling.
const MAX_CALLS: usize = 128;

struct Definition<'a> {
    parameters: &'a Value,
    strict: bool,
}

#[derive(Default)]
pub(super) struct Declarations<'a> {
    schemas: HashMap<&'a str, Definition<'a>>,
    budget: WorkBudget,
}
impl<'a> Declarations<'a> {
    pub fn is_empty(&self) -> bool {
        self.schemas.is_empty()
    }
    pub fn add(&mut self, tools: &'a [Value]) -> ToolResult<()> {
        for tool in tools {
            schema::json_value(tool, false, 0)?;
            if tool.get("type").and_then(Value::as_str) != Some("function") {
                return Err(ToolError::Value("Expected function tool".into()));
            }
            let function = tool.get("function").ok_or_else(|| ToolError::Value("Missing function".into()))?;
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| ToolError::Value("Missing function name".into()))?;
            let parameters = function.get("parameters").unwrap_or(&EMPTY_DICT);
            self.budget.inspect(parameters)?;
            schema::check_schema(parameters, parameters, 0, &mut self.budget)?;
            let strict = match function.get("strict") {
                Some(Value::Bool(value)) => *value,
                None | Some(Value::Null) => false,
                _ => return Err(ToolError::Value("Expected a Boolean strict flag".into())),
            };
            if self.schemas.insert(name, Definition { parameters, strict }).is_some() {
                return Err(ToolError::Value("Duplicate function name".into()));
            }
        }
        Ok(())
    }
    pub fn check_choice(&self, r: &ToolRequest) -> ToolResult<()> {
        match &r.tool_choice {
            Value::Null => Ok(()),
            Value::Str(s) if s == "none" || s == "auto" || (s == "required" && !self.is_empty()) => Ok(()),
            Value::Dict(_)
                if r.tool_choice.get("type").and_then(Value::as_str) == Some("function")
                    && r.choice_name().is_some_and(|name| self.schemas.contains_key(name)) =>
            {
                Ok(())
            }
            _ => Err(ToolError::Value("Invalid tool choice or missing declaration".into())),
        }
    }
    pub fn check_call(&self, r: &ToolRequest, name: &str, index: usize, position: usize) -> ToolResult<()> {
        if index >= MAX_CALLS {
            return Err(malformed("Too many calls.", "too_many_calls"));
        }
        if position != index + 1 {
            return Err(malformed("Unexpected XTML call index.", "call_index"));
        }
        if r.tool_choice.as_str() == Some("none") || r.choice_name().is_some_and(|wanted| wanted != name) {
            return Err(malformed("Tool choice forbids this call.", "tool_choice"));
        }
        if index != 0 && (!r.parallel_tool_calls || r.choice_name().is_some()) {
            return Err(malformed("Only one call is permitted.", "parallel_calls"));
        }
        if !self.schemas.contains_key(name) {
            return Err(malformed("Undeclared tool.", "unknown_function"));
        }
        Ok(())
    }
}

fn bad_value() -> ToolError {
    malformed("Invalid XTML argument value.", "parameter_json")
}

pub(super) struct Pending {
    name: String,
    args: Dict,
    whole: bool,
}
impl Pending {
    pub fn new(name: String) -> Self {
        Self { name, args: Dict::new(), whole: false }
    }
    pub fn insert(&mut self, key: String, kind: &str, body: String) -> ToolResult<()> {
        if self.whole || self.args.contains_key(&key) {
            return Err(bad_value());
        }
        let value = if kind == "string" {
            Value::Str(body)
        } else {
            let parsed = strict_value(&body).map_err(|_| bad_value())?;
            if json_type(&parsed) != kind {
                return Err(bad_value());
            }
            parsed
        };
        self.args.insert(key, value);
        Ok(())
    }
    pub fn object(&mut self, body: &str) -> ToolResult<()> {
        if self.whole || !self.args.is_empty() {
            return Err(bad_value());
        }
        let Value::Dict(args) = strict_value(body).map_err(|_| bad_value())? else {
            return Err(bad_value());
        };
        self.args = args;
        self.whole = true;
        Ok(())
    }
    pub fn finish(self, declared: &Declarations<'_>, budget: &mut WorkBudget, index: usize) -> ToolResult<super::Call> {
        let definition = declared
            .schemas
            .get(self.name.as_str())
            .ok_or_else(|| malformed("Undeclared tool.", "unknown_function"))?;
        // Validate the complete object, including required keys and cross-field constraints,
        // before the first observable delta or call ID exists.
        let value = Value::Dict(self.args);
        schema::json_value(&value, false, 0).map_err(|_| bad_value())?;
        let root = definition.parameters;
        let mut unchecked = Vec::new();
        if !schema::matches(&value, root, root, budget).map_err(|_| bad_value())? {
            let mut soft = (!definition.strict).then_some(&mut unchecked);
            output::unchecked(&mut soft, "schema_mismatch", "Arguments do not match the tool schema.")?;
        }
        let value = output::call_value(new_call_id(), &self.name, value.as_dict().ok_or_else(bad_value)?)?;
        Ok(super::Call { index, value, unchecked })
    }
}
