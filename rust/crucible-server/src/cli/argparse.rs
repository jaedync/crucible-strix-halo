//! The subset of Python 3.14 argparse that server/__main__.py uses: long options with one value or none, a single
//! positional, abbreviations, \`--\`, \`--name=value\`, -h/--help, --version, BooleanOptionalAction, choices, metavars,
//! and the usage, help and error texts of argparse.HelpFormatter, byte for byte (no color: argparse colors only a
//! terminal). Each function names its argparse original.
use std::collections::HashMap;

/// A parsed value (the Namespace attribute).
#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<String>),
}

impl Arg {
    pub fn int(&self) -> Option<i64> {
        match self {
            Arg::Int(i) => Some(*i),
            _ => None,
        }
    }
    pub fn float(&self) -> Option<f64> {
        match self {
            Arg::Float(f) => Some(*f),
            _ => None,
        }
    }
    pub fn str(&self) -> Option<&str> {
        match self {
            Arg::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn flag(&self) -> bool {
        matches!(self, Arg::Bool(true))
    }
    pub fn is_none(&self) -> bool {
        matches!(self, Arg::None)
    }
}

/// A failed type conversion: argparse "invalid <type> value: <repr>" (Type), or an ArgumentTypeError text.
pub enum Conv {
    Type(&'static str),
    Message(String),
}

pub type Converter = fn(&str) -> Result<Arg, Conv>;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Store,
    StoreTrue,
    Append,
    BoolOptional,
    Help,
    Version,
}

/// argparse.Action as this parser needs it.
#[derive(Clone)]
pub struct Action {
    pub option_strings: Vec<String>,
    pub dest: String,
    pub kind: Kind,
    pub convert: Option<Converter>,
    pub choices: Option<Vec<String>>,
    pub default: Arg,
    /// A str default (argparse converts it with the type when the option is absent).
    pub default_is_str: bool,
    pub metavar: Option<String>,
    pub help: Option<String>,
    pub required: bool,
}

impl Action {
    fn nargs_zero(&self) -> bool {
        !matches!(self.kind, Kind::Store | Kind::Append)
    }
    fn positional(&self) -> bool {
        self.option_strings.is_empty()
    }
    /// _get_action_name
    fn name(&self) -> String {
        if !self.option_strings.is_empty() {
            self.option_strings.join("/")
        } else if let Some(m) = &self.metavar {
            m.clone()
        } else {
            self.dest.clone()
        }
    }
}

/// The end of a parse that does not give a namespace: argparse printed a text and called sys.exit.
#[derive(Debug, PartialEq)]
pub struct Exit {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

pub type Namespace = HashMap<String, Arg>;

pub struct Parser {
    pub prog: String,
    pub description: Option<String>,
    pub version: String,
    pub actions: Vec<Action>,
    /// shutil.get_terminal_size().columns
    pub columns: usize,
}

/// One option_tuple of _parse_optional: (action index or None, option string, explicit argument).
type OptionTuple = (Option<usize>, String, Option<String>, Option<String>);

fn py_repr(s: &str) -> String {
    crucible_chat::qwen4::py_repr(&crucible_chat::Value::str(s))
}

impl Parser {
    pub fn new(prog: &str, description: &str, version: &str, columns: usize) -> Parser {
        let help = Action {
            option_strings: vec!["-h".into(), "--help".into()],
            dest: "help".into(),
            kind: Kind::Help,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("show this help message and exit".into()),
            required: false,
        };
        Parser {
            prog: prog.into(),
            description: Some(description.into()),
            version: version.into(),
            actions: vec![help],
            columns,
        }
    }

    pub fn add(&mut self, action: Action) {
        self.actions.push(action);
    }

    fn option_index(&self) -> Vec<(String, usize)> {
        let mut out = vec![];
        for (i, a) in self.actions.iter().enumerate() {
            for s in &a.option_strings {
                out.push((s.clone(), i));
            }
        }
        out
    }

    fn lookup(&self, option: &str) -> Option<usize> {
        self.option_index().into_iter().find(|(s, _)| s == option).map(|(_, i)| i)
    }

    /// _parse_optional
    fn parse_optional(&self, arg: &str) -> Result<Option<Vec<OptionTuple>>, String> {
        let chars: Vec<char> = arg.chars().collect();
        if chars.is_empty() || chars[0] != '-' {
            return Ok(None);
        }
        if let Some(i) = self.lookup(arg) {
            return Ok(Some(vec![(Some(i), arg.into(), None, None)]));
        }
        if chars.len() == 1 {
            return Ok(None);
        }
        if let Some((option, explicit)) = arg.split_once('=') {
            if let Some(i) = self.lookup(option) {
                return Ok(Some(vec![(Some(i), option.into(), Some("=".into()), Some(explicit.into()))]));
            }
        }
        let tuples = self.option_tuples(arg);
        if !tuples.is_empty() {
            return Ok(Some(tuples));
        }
        // _negative_number_matcher '-\.?\d': no option of this parser looks like a negative number.
        let negative =
            chars[1].is_ascii_digit() || (chars[1] == '.' && chars.get(2).is_some_and(|c| c.is_ascii_digit()));
        if negative || arg.contains(' ') {
            return Ok(None);
        }
        Ok(Some(vec![(None, arg.into(), None, None)]))
    }

    /// _get_option_tuples (allow_abbrev)
    fn option_tuples(&self, option: &str) -> Vec<OptionTuple> {
        let mut result = vec![];
        let chars: Vec<char> = option.chars().collect();
        let (prefix, sep, explicit) = match option.split_once('=') {
            Some((p, e)) => (p.to_string(), Some("=".to_string()), Some(e.to_string())),
            None => (option.to_string(), None, None),
        };
        if chars[1] == '-' {
            for (s, i) in self.option_index() {
                if s.starts_with(&prefix) {
                    result.push((Some(i), s, sep.clone(), explicit.clone()));
                }
            }
        } else {
            let short: String = chars[..2].iter().collect();
            let short_explicit: String = chars[2..].iter().collect();
            for (s, i) in self.option_index() {
                if s == short {
                    result.push((Some(i), s, Some(String::new()), Some(short_explicit.clone())));
                } else if s.starts_with(&prefix) {
                    result.push((Some(i), s, sep.clone(), explicit.clone()));
                }
            }
        }
        result
    }

    /// parse_args: the namespace, or the exit (help, version, an error with usage).
    pub fn parse_args(&self, args: &[String]) -> Result<Namespace, Exit> {
        match self.parse_known(args) {
            Ok((ns, extras)) if extras.is_empty() => Ok(ns),
            Ok((_, extras)) => Err(self.error(&format!("unrecognized arguments: {}", extras.join(" ")))),
            Err(ParseEnd::Error(message)) => Err(self.error(&message)),
            Err(ParseEnd::Exit(exit)) => Err(exit),
        }
    }

    /// error: the usage, then "prog: error: message", on stderr; exit 2.
    pub fn error(&self, message: &str) -> Exit {
        Exit {
            code: 2,
            stdout: String::new(),
            stderr: format!("{}{}: error: {}\n", self.format_usage(), self.prog, message),
        }
    }

    fn arg_error(action: &Action, message: &str) -> ParseEnd {
        ParseEnd::Error(format!("argument {}: {}", action.name(), message))
    }

    /// _parse_known_args (not intermixed)
    fn parse_known(&self, args: &[String]) -> Result<(Namespace, Vec<String>), ParseEnd> {
        let mut ns: Namespace = HashMap::new();
        for a in &self.actions {
            if !matches!(a.kind, Kind::Help | Kind::Version) {
                ns.insert(a.dest.clone(), a.default.clone());
            }
        }
        let mut indices: HashMap<usize, Vec<OptionTuple>> = HashMap::new();
        let mut pattern = String::new();
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--" {
                pattern.push('-');
                for _ in i + 1..args.len() {
                    pattern.push('A');
                }
                break;
            }
            match self.parse_optional(&args[i]).map_err(ParseEnd::Error)? {
                None => pattern.push('A'),
                Some(t) => {
                    indices.insert(i, t);
                    pattern.push('O');
                }
            }
            i += 1;
        }
        let pat: Vec<char> = pattern.chars().collect();
        let mut seen: Vec<usize> = vec![];
        let mut extras: Vec<String> = vec![];
        let mut positionals: Vec<usize> = (0..self.actions.len()).filter(|&i| self.actions[i].positional()).collect();
        let max_option = indices.keys().copied().max();
        let mut start = 0usize;
        let mut st = State { ns: &mut ns, seen: &mut seen };
        if let Some(max_option) = max_option {
            while start <= max_option {
                let mut next = start;
                while next <= max_option && !indices.contains_key(&next) {
                    next += 1;
                }
                if start != next {
                    let end = self.consume_positionals(&mut st, &mut positionals, args, &pat, start)?;
                    if end > start {
                        start = end;
                        continue;
                    }
                    start = end;
                }
                if !indices.contains_key(&start) {
                    extras.extend(args[start..next].iter().cloned());
                    start = next;
                }
                start = self.consume_optional(&mut st, &indices, &mut extras, args, &pat, start)?;
            }
        }
        let stop = self.consume_positionals(&mut st, &mut positionals, args, &pat, start)?;
        extras.extend(args[stop..].iter().cloned());
        let mut required = vec![];
        for (i, a) in self.actions.iter().enumerate() {
            if seen.contains(&i) {
                continue;
            }
            if a.required {
                required.push(a.name());
            } else if a.default_is_str {
                if let (Arg::Str(text), Some(convert)) = (&a.default, a.convert) {
                    let value = self.get_value(a, text)?;
                    let _ = convert;
                    ns.insert(a.dest.clone(), value);
                }
            }
        }
        if !required.is_empty() {
            return Err(ParseEnd::Error(format!("the following arguments are required: {}", required.join(", "))));
        }
        Ok((ns, extras))
    }

    /// consume_optional
    fn consume_optional(
        &self,
        st: &mut State,
        indices: &HashMap<usize, Vec<OptionTuple>>,
        extras: &mut Vec<String>,
        args: &[String],
        pat: &[char],
        start: usize,
    ) -> Result<usize, ParseEnd> {
        let tuples = &indices[&start];
        if tuples.len() > 1 {
            let options: Vec<&str> = tuples.iter().map(|t| t.1.as_str()).collect();
            return Err(ParseEnd::Error(format!(
                "ambiguous option: {} could match {}",
                args[start],
                options.join(", ")
            )));
        }
        let (mut action, mut option, mut sep, mut explicit) = tuples[0].clone();
        let mut taken: Vec<(usize, Vec<String>, String)> = vec![];
        let stop;
        loop {
            let Some(index) = action else {
                extras.push(args[start].clone());
                return Ok(start + 1);
            };
            let a = &self.actions[index];
            if let Some(arg) = explicit.clone() {
                let count = if a.nargs_zero() { 0 } else { 1 };
                let second = option.chars().nth(1).unwrap_or('-');
                if count == 0 && second != '-' && !arg.is_empty() {
                    if sep.as_deref().is_some_and(|s| !s.is_empty()) || arg.starts_with('-') {
                        return Err(Self::arg_error(a, &format!("ignored explicit argument {}", py_repr(&arg))));
                    }
                    taken.push((index, vec![], option.clone()));
                    let first: char = arg.chars().next().unwrap_or('-');
                    let next_option = format!("-{first}");
                    if let Some(next) = self.lookup(&next_option) {
                        action = Some(next);
                        option = next_option;
                        let rest: String = arg.chars().skip(1).collect();
                        if rest.is_empty() {
                            sep = None;
                            explicit = None;
                        } else if let Some(r) = rest.strip_prefix('=') {
                            sep = Some("=".into());
                            explicit = Some(r.into());
                        } else {
                            sep = Some(String::new());
                            explicit = Some(rest);
                        }
                    } else {
                        extras.push(format!("-{arg}"));
                        stop = start + 1;
                        break;
                    }
                } else if count == 1 {
                    stop = start + 1;
                    taken.push((index, vec![arg], option.clone()));
                    break;
                } else {
                    return Err(Self::arg_error(a, &format!("ignored explicit argument {}", py_repr(&arg))));
                }
            } else {
                let from = start + 1;
                let count = if a.nargs_zero() {
                    0
                } else if pat.get(from) == Some(&'A') {
                    1
                } else {
                    return Err(Self::arg_error(a, "expected one argument"));
                };
                stop = from + count;
                taken.push((index, args[from..stop].to_vec(), option.clone()));
                break;
            }
        }
        for (index, values, option) in taken {
            self.take_action(st, index, &values, Some(&option))?;
        }
        Ok(stop)
    }

    /// consume_positionals: the single positional of this parser takes one 'A' (pattern '-*A-*').
    fn consume_positionals(
        &self,
        st: &mut State,
        positionals: &mut Vec<usize>,
        args: &[String],
        pat: &[char],
        start: usize,
    ) -> Result<usize, ParseEnd> {
        let Some(&index) = positionals.first() else { return Ok(start) };
        let mut end = start;
        while pat.get(end) == Some(&'-') {
            end += 1;
        }
        if pat.get(end) != Some(&'A') {
            return Ok(start);
        }
        end += 1;
        while pat.get(end) == Some(&'-') {
            end += 1;
        }
        let mut values: Vec<String> = args[start..end].to_vec();
        if pat[start..end].contains(&'-') {
            if let Some(p) = values.iter().position(|v| v == "--") {
                values.remove(p);
            }
        }
        self.take_action(st, index, &values, None)?;
        positionals.remove(0);
        Ok(end)
    }

    /// take_action (no mutually exclusive groups in this parser)
    fn take_action(
        &self,
        st: &mut State,
        index: usize,
        values: &[String],
        option: Option<&str>,
    ) -> Result<(), ParseEnd> {
        st.seen.push(index);
        let a = &self.actions[index];
        match a.kind {
            Kind::Help => Err(ParseEnd::Exit(Exit { code: 0, stdout: self.format_help(), stderr: String::new() })),
            Kind::Version => {
                let mut f = Formatter::new(&self.prog, self.columns);
                let text = f.format_text(&self.version);
                Err(ParseEnd::Exit(Exit { code: 0, stdout: finish(&text), stderr: String::new() }))
            }
            Kind::StoreTrue => {
                st.ns.insert(a.dest.clone(), Arg::Bool(true));
                Ok(())
            }
            Kind::BoolOptional => {
                let on = !option.unwrap_or("").starts_with("--no-");
                st.ns.insert(a.dest.clone(), Arg::Bool(on));
                Ok(())
            }
            Kind::Store | Kind::Append => {
                let value = self.get_value(a, &values[0])?;
                self.check_value(a, &value)?;
                if a.kind == Kind::Append {
                    let mut list = match st.ns.remove(&a.dest) {
                        Some(Arg::List(l)) => l,
                        _ => vec![],
                    };
                    list.push(match value {
                        Arg::Str(s) => s,
                        other => format!("{other:?}"),
                    });
                    st.ns.insert(a.dest.clone(), Arg::List(list));
                } else {
                    st.ns.insert(a.dest.clone(), value);
                }
                Ok(())
            }
        }
    }

    /// _get_value
    fn get_value(&self, a: &Action, text: &str) -> Result<Arg, ParseEnd> {
        match a.convert {
            None => Ok(Arg::Str(text.into())),
            Some(convert) => convert(text).map_err(|e| match e {
                Conv::Type(name) => Self::arg_error(a, &format!("invalid {name} value: {}", py_repr(text))),
                Conv::Message(m) => Self::arg_error(a, &m),
            }),
        }
    }

    /// _check_value: str(value) against the choices (all choices here are ints or strs).
    fn check_value(&self, a: &Action, value: &Arg) -> Result<(), ParseEnd> {
        let Some(choices) = &a.choices else { return Ok(()) };
        let text = match value {
            Arg::Int(i) => i.to_string(),
            Arg::Str(s) => s.clone(),
            other => format!("{other:?}"),
        };
        if choices.contains(&text) {
            return Ok(());
        }
        let listed: Vec<String> = choices.iter().map(|c| py_repr(c)).collect();
        Err(Self::arg_error(a, &format!("invalid choice: {} (choose from {})", py_repr(&text), listed.join(", "))))
    }

    /// format_usage
    pub fn format_usage(&self) -> String {
        let mut f = Formatter::new(&self.prog, self.columns);
        finish(&f.format_usage(&self.actions))
    }

    /// format_help
    pub fn format_help(&self) -> String {
        let mut f = Formatter::new(&self.prog, self.columns);
        let mut out = f.format_usage(&self.actions);
        if let Some(d) = &self.description {
            out += &f.format_text(d);
        }
        let positionals: Vec<&Action> = self.actions.iter().filter(|a| a.positional()).collect();
        let optionals: Vec<&Action> = self.actions.iter().filter(|a| !a.positional()).collect();
        for (heading, group) in [("positional arguments", positionals), ("options", optionals)] {
            out += &f.section(heading, &group);
        }
        finish(&out)
    }
}

struct State<'a> {
    ns: &'a mut Namespace,
    seen: &'a mut Vec<usize>,
}

enum ParseEnd {
    Error(String),
    Exit(Exit),
}

/// HelpFormatter.format_help: three or more new lines become two; one new line at the end.
fn finish(text: &str) -> String {
    let mut out = String::new();
    let mut run = 0;
    for c in text.chars() {
        if c == '\n' {
            run += 1;
            if run <= 2 {
                out.push(c);
            }
        } else {
            run = 0;
            out.push(c);
        }
    }
    if out.trim_matches('\n').is_empty() {
        return String::new();
    }
    out.trim_matches('\n').to_string() + "\n"
}

/// argparse.HelpFormatter (indent_increment 2, max_help_position 24, width = columns - 2).
struct Formatter {
    prog: String,
    width: usize,
    max_help_position: usize,
    current_indent: usize,
}

impl Formatter {
    fn new(prog: &str, columns: usize) -> Formatter {
        let width = columns.saturating_sub(2);
        Formatter {
            prog: prog.into(),
            width,
            max_help_position: 24.min((width as i64 - 20).max(4) as usize),
            current_indent: 0,
        }
    }

    fn format_text(&mut self, text: &str) -> String {
        let text = text.replace("%(prog)s", &self.prog);
        let width = (self.width as i64 - self.current_indent as i64).max(11) as usize;
        let indent = " ".repeat(self.current_indent);
        let lines = wrap(&collapse(&text), width);
        lines.iter().map(|l| format!("{indent}{l}")).collect::<Vec<_>>().join("\n") + "\n\n"
    }

    /// _metavar_formatter(action, default)(1)
    fn metavar(a: &Action, default: &str) -> String {
        if let Some(m) = &a.metavar {
            m.clone()
        } else if let Some(c) = &a.choices {
            format!("{{{}}}", c.join(","))
        } else {
            default.into()
        }
    }

    fn default_metavar(a: &Action) -> String {
        if a.positional() {
            a.dest.clone()
        } else {
            a.dest.to_uppercase()
        }
    }

    /// _get_actions_usage_parts (no groups)
    fn usage_parts(actions: &[Action]) -> (Vec<String>, usize) {
        let mut parts = vec![];
        let optionals: Vec<&Action> = actions.iter().filter(|a| !a.positional()).collect();
        let positionals: Vec<&Action> = actions.iter().filter(|a| a.positional()).collect();
        for a in &optionals {
            let part = if a.nargs_zero() {
                if a.kind == Kind::BoolOptional {
                    a.option_strings.join(" | ")
                } else {
                    a.option_strings[0].clone()
                }
            } else {
                format!("{} {}", a.option_strings[0], Self::metavar(a, &Self::default_metavar(a)))
            };
            parts.push(if a.required { part } else { format!("[{part}]") });
        }
        let pos_start = parts.len();
        for a in &positionals {
            parts.push(Self::metavar(a, &Self::default_metavar(a)));
        }
        (parts, pos_start)
    }

    /// _format_usage
    fn format_usage(&mut self, actions: &[Action]) -> String {
        let prefix = "usage: ";
        let prog = self.prog.clone();
        let (parts, pos_start) = Self::usage_parts(actions);
        let mut all = vec![prog.clone()];
        all.extend(parts.iter().filter(|p| !p.is_empty()).cloned());
        let mut usage = all.join(" ");
        let text_width = self.width as i64 - self.current_indent as i64;
        let len = |s: &str| s.chars().count() as i64;
        if len(prefix) + len(&usage) > text_width {
            let opt_parts = &parts[..pos_start];
            let pos_parts = &parts[pos_start..];
            let get_lines = |parts: &[String], indent: &str, prefix: Option<&str>| -> Vec<String> {
                let mut lines = vec![];
                let mut line: Vec<String> = vec![];
                let indent_length = len(indent);
                let mut line_len = match prefix {
                    Some(p) => len(p) - 1,
                    None => indent_length - 1,
                };
                for part in parts {
                    let part_len = len(part);
                    if line_len + 1 + part_len > text_width && !line.is_empty() {
                        lines.push(format!("{indent}{}", line.join(" ")));
                        line.clear();
                        line_len = indent_length - 1;
                    }
                    line.push(part.clone());
                    line_len += part_len + 1;
                }
                if !line.is_empty() {
                    lines.push(format!("{indent}{}", line.join(" ")));
                }
                if prefix.is_some() {
                    let first: String = lines[0].chars().skip(indent_length as usize).collect();
                    lines[0] = first;
                }
                lines
            };
            let prog_len = len(&prog);
            let lines: Vec<String> = if (len(prefix) + prog_len) as f64 <= 0.75 * text_width as f64 {
                let indent = " ".repeat((len(prefix) + prog_len + 1) as usize);
                let mut with_prog = vec![prog.clone()];
                if !opt_parts.is_empty() {
                    with_prog.extend(opt_parts.iter().cloned());
                    let mut l = get_lines(&with_prog, &indent, Some(prefix));
                    l.extend(get_lines(pos_parts, &indent, None));
                    l
                } else if !pos_parts.is_empty() {
                    with_prog.extend(pos_parts.iter().cloned());
                    get_lines(&with_prog, &indent, Some(prefix))
                } else {
                    vec![prog.clone()]
                }
            } else {
                let indent = " ".repeat(len(prefix) as usize);
                let joined: Vec<String> = opt_parts.iter().chain(pos_parts.iter()).cloned().collect();
                let mut l = get_lines(&joined, &indent, None);
                if l.len() > 1 {
                    l = get_lines(opt_parts, &indent, None);
                    l.extend(get_lines(pos_parts, &indent, None));
                }
                let mut with_prog = vec![prog.clone()];
                with_prog.extend(l);
                with_prog
            };
            usage = lines.join("\n");
        }
        format!("{prefix}{usage}\n\n")
    }

    /// _format_action_invocation
    fn invocation(a: &Action) -> String {
        if a.positional() {
            Self::metavar(a, &Self::default_metavar(a))
        } else if a.nargs_zero() {
            a.option_strings.join(", ")
        } else {
            format!("{} {}", a.option_strings.join(", "), Self::metavar(a, &Self::default_metavar(a)))
        }
    }

    /// start_section, add_arguments, end_section, _Section.format_help
    fn section(&mut self, heading: &str, actions: &[&Action]) -> String {
        self.current_indent += 2;
        let max_length = actions.iter().map(|a| Self::invocation(a).chars().count() + self.current_indent).max();
        let mut items = String::new();
        for a in actions {
            items += &self.format_action(a, max_length.unwrap_or(0));
        }
        self.current_indent -= 2;
        if items.is_empty() {
            return String::new();
        }
        format!("\n{}{heading}:\n{items}\n", " ".repeat(self.current_indent))
    }

    /// _format_action
    fn format_action(&self, a: &Action, action_max_length: usize) -> String {
        let help_position = (action_max_length + 2).min(self.max_help_position);
        let help_width = (self.width as i64 - help_position as i64).max(11) as usize;
        let action_width = help_position as i64 - self.current_indent as i64 - 2;
        let header = Self::invocation(a);
        let indent = " ".repeat(self.current_indent);
        let help = a.help.as_deref().unwrap_or("");
        let (mut out, indent_first) = if help.is_empty() {
            (format!("{indent}{header}\n"), 0)
        } else if header.chars().count() as i64 <= action_width {
            (format!("{indent}{header:<w$}  ", w = action_width.max(0) as usize), 0)
        } else {
            (format!("{indent}{header}\n"), help_position)
        };
        if !help.trim().is_empty() {
            let text = help.replace("%%", "%");
            let lines = wrap(&collapse(&text), help_width);
            if let Some(first) = lines.first() {
                out += &format!("{}{first}\n", " ".repeat(indent_first));
                for line in &lines[1..] {
                    out += &format!("{}{line}\n", " ".repeat(help_position));
                }
            }
        } else if !out.ends_with('\n') {
            out.push('\n');
        }
        out
    }
}

/// HelpFormatter._whitespace_matcher (r'\s+', re.ASCII) to one space, then strip.
fn collapse(text: &str) -> String {
    let ws = |c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c');
    text.split(ws).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

fn is_ws(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\x0b' | '\x0c' | '\r' | ' ')
}

/// \w of a Python str pattern.
fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// [^\d\W]: a word character that is not a digit.
fn is_letter(c: char) -> bool {
    is_word(c) && !c.is_numeric()
}

/// [\w!"'&.,?]
fn is_word_punct(c: char) -> bool {
    is_word(c) || "!\"'&.,?".contains(c)
}

/// textwrap.TextWrapper.wordsep_re split: the chunks of the text.
fn chunks(text: &str) -> Vec<String> {
    let c: Vec<char> = text.chars().collect();
    let at = |i: usize| c.get(i).copied();
    let dashes_then_word = |j: usize| -> bool {
        let mut k = j;
        while at(k) == Some('-') {
            k += 1;
        }
        k - j >= 2 && at(k).is_some_and(is_word)
    };
    let mut out = vec![];
    let mut i = 0;
    while i < c.len() {
        let end;
        if is_ws(c[i]) {
            let mut k = i;
            while k < c.len() && is_ws(c[k]) {
                k += 1;
            }
            end = k;
        } else if i > 0 && is_word_punct(c[i - 1]) && dashes_then_word(i) {
            let mut k = i;
            while at(k) == Some('-') {
                k += 1;
            }
            end = k;
        } else {
            let mut j = i + 1;
            loop {
                // the hyphenated word alternative
                if at(j) == Some('-') {
                    let behind = (j >= 2 && is_letter(c[j - 2]) && is_letter(c[j - 1]))
                        || (j >= 3 && is_letter(c[j - 3]) && c[j - 2] == '-' && is_letter(c[j - 1]));
                    let ahead = at(j + 1).is_some_and(is_letter)
                        && (at(j + 2).is_some_and(is_letter)
                            || (at(j + 2) == Some('-') && at(j + 3).is_some_and(is_letter)));
                    if behind && ahead {
                        end = j + 1;
                        break;
                    }
                }
                if j >= c.len() || is_ws(c[j]) {
                    end = j;
                    break;
                }
                if is_word_punct(c[j - 1]) && dashes_then_word(j) {
                    end = j;
                    break;
                }
                j += 1;
            }
        }
        out.push(c[i..end].iter().collect());
        i = end;
    }
    out
}

/// textwrap.wrap(text, width) with the TextWrapper defaults.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let len = |s: &String| s.chars().count();
    let mut rev: Vec<String> = chunks(text);
    rev.reverse();
    let mut lines: Vec<String> = vec![];
    while !rev.is_empty() {
        let mut cur: Vec<String> = vec![];
        let mut cur_len = 0;
        if rev.last().is_some_and(|s| s.trim().is_empty()) && !lines.is_empty() {
            rev.pop();
        }
        while let Some(last) = rev.last() {
            let l = len(last);
            if cur_len + l <= width {
                cur_len += l;
                cur.push(rev.pop().unwrap_or_default());
            } else {
                break;
            }
        }
        if rev.last().is_some_and(|s| len(s) > width) {
            // _handle_long_word
            let space_left = if width < 1 { 1 } else { width - cur_len };
            let chunk: Vec<char> = rev.last().map(|s| s.chars().collect()).unwrap_or_default();
            let mut end = space_left;
            if chunk.len() > space_left {
                let hyphen = chunk[..space_left].iter().rposition(|&ch| ch == '-');
                if let Some(h) = hyphen {
                    if h > 0 && chunk[..h].iter().any(|&ch| ch != '-') {
                        end = h + 1;
                    }
                }
            }
            cur.push(chunk[..end].iter().collect());
            let rest: String = chunk[end..].iter().collect();
            if let Some(last) = rev.last_mut() {
                *last = rest;
            }
        }
        if cur.last().is_some_and(|s| s.trim().is_empty()) {
            cur.pop();
        }
        if !cur.is_empty() {
            lines.push(cur.concat());
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_end_of_options_preserves_flag_like_checkpoint(name in "--[a-z=0-9-]{0,20}") {
            let parser = super::super::options::parser("crucible", "test", 80);
            let ns = parser.parse_args(&["--".into(), name.clone()]).unwrap();
            prop_assert_eq!(&ns["checkpoint"], &Arg::Str(name));
        }

        #[test]
        fn prop_append_preserves_order_and_embedded_equals(
            values in prop::collection::vec("[a-z][a-z=0-9:]{0,16}", 1..6),
        ) {
            let parser = super::super::options::parser("crucible", "test", 80);
            let mut args = vec!["model".to_owned()];
            for (i, value) in values.iter().enumerate() {
                if i % 2 == 0 {
                    args.push(format!("--allowed-host={value}"));
                } else {
                    args.extend(["--allowed-host".into(), value.clone()]);
                }
            }
            let ns = parser.parse_args(&args).unwrap();
            prop_assert_eq!(&ns["allowed_host"], &Arg::List(values));
        }
    }

    #[test]
    fn chunks_follow_textwrap() {
        // textwrap.TextWrapper()._split("Hello there -- you goof-ball, use the -b option!")
        let expected = [
            "Hello", " ", "there", " ", "--", " ", "you", " ", "goof-", "ball,", " ", "use", " ", "the", " ", "-b",
            " ", "option!",
        ];
        assert_eq!(chunks("Hello there -- you goof-ball, use the -b option!"), expected);
        assert_eq!(
            chunks("the --no-clamp-max-tokens flag"),
            ["the", " ", "--no-", "clamp-", "max-", "tokens", " ", "flag"]
        );
    }

    #[test]
    fn wrap_breaks_like_textwrap() {
        assert_eq!(wrap("aaaa bbbb cccc", 9), ["aaaa bbbb", "cccc"]);
        assert_eq!(wrap("abcdefghij", 4), ["abcd", "efgh", "ij"]);
    }
}
