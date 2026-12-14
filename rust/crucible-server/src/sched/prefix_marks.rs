//! server/prefix_marks.py: privacy-safe marks of the shared prompt head, for the crucible_turn line.
//!
//! The marks show where two new sessions part: in the reasoning line that the template renders before the tools, in
//! the tools block, in one tool definition, or after the tools block. The log gets only short keyed hashes and token
//! counts, never text, tool names or argument schemas.
//!
//! Hash: BLAKE2b keyed with 16 random bytes that each process makes once and keeps only in memory, cut to 10 hex
//! digits. A new process has a new key: hashes compare only within one server run.
//!
//! The tokenizer side (the template render, render_prompt and encode_prompt of server/tokenization.py) is the
//! HeadTokenizer trait: the Rust server has no ModelTokenizer port yet (its tokenizer is the Python helper over RPC).
use super::digest::{blake2b, hex};
use super::sync::lock;
use crate::request::Request;
use crucible_chat::{pyjson, Dict, Value};
use indexmap::IndexMap;
use std::sync::{Mutex, OnceLock};

pub const HASH_DIGITS: usize = 10;
/// The first 64 tool definitions get a hash each; prefix_tool_count gives the full count.
pub const TOOL_HASH_CAP: usize = 64;
/// Heads of recent sessions; a repeat turn of a session skips the renders and the encode.
pub const CACHE_ENTRIES: usize = 64;

/// The process secrets: the hash key (_KEY) and the sentinel nonce (_NONCE).
struct Secrets {
    key: [u8; 16],
    nonce: String,
}

fn random_bytes<const N: usize>() -> [u8; N] {
    let mut bytes = [0u8; N];
    // os.urandom: the kernel source. Without it the process cannot keep the marks secret, so it stops.
    let read = std::fs::File::open("/dev/urandom").and_then(|mut f| std::io::Read::read_exact(&mut f, &mut bytes));
    if let Err(e) = read {
        panic!("prefix_marks: /dev/urandom: {e}");
    }
    bytes
}

fn secrets() -> &'static Secrets {
    static SECRETS: OnceLock<Secrets> = OnceLock::new();
    SECRETS.get_or_init(|| Secrets { key: random_bytes::<16>(), nonce: hex(&random_bytes::<8>()) })
}

/// SYSTEM_SENTINEL: the system content of the head render; client text cannot hold it (a per-process nonce).
pub fn system_sentinel() -> String {
    format!("\u{2063}crucible-system-mark-{}\u{2063}", secrets().nonce)
}

/// USER_SENTINEL
pub fn user_sentinel() -> String {
    format!("\u{2063}crucible-user-mark-{}\u{2063}", secrets().nonce)
}

/// The tokenizer operations that the marks use (server/tokenization.py ModelTokenizer). An Err is any exception:
/// the marks are then empty.
pub trait HeadTokenizer {
    /// tokenizer.template.render(messages, request.enable_thinking, request.reasoning_effort, (), "auto",
    /// add_generation_prompt=False, **effort_option(request)): the head without tools.
    fn render_template(&self, messages: &[Value], request: &Request) -> Result<String, String>;
    /// tokenizer.render_prompt(request, add_generation_prompt=False, messages=messages): (text, restore table).
    fn render_prompt(&self, request: &Request, messages: &[Value]) -> Result<(String, Value), String>;
    /// tokenizer.encode_prompt(text, restore)
    fn encode_prompt(&self, text: &str, restore: &Value) -> Result<Vec<i64>, String>;
}

/// One cached head: the marks and (count, digest) of each head encode. No text and no token IDs.
#[derive(Clone, Debug)]
pub struct HeadEntry {
    pub fields: Dict,
    pub prefixes: Vec<(usize, [u8; 16])>,
    /// True when the family renders tools after system content (e.g. DeepSeek-V4.1 `## Tools`),
    /// so the tools block terminates at `system_end` rather than before system content.
    pub tools_at_system_end: bool,
}

/// The marks state of one tokenizer (tokenizer._prefix_marks_cache) with the hash key.
pub struct PrefixMarks {
    key: [u8; 16],
    pub cache: Mutex<IndexMap<[u8; 16], HeadEntry>>,
}

impl Default for PrefixMarks {
    fn default() -> Self {
        PrefixMarks::new()
    }
}

impl PrefixMarks {
    /// The process key.
    pub fn new() -> PrefixMarks {
        PrefixMarks::with_key(secrets().key)
    }

    /// Another key (the monkeypatch of prefix_marks._KEY in the tests).
    pub fn with_key(key: [u8; 16]) -> PrefixMarks {
        PrefixMarks { key, cache: Mutex::new(IndexMap::new()) }
    }

    /// keyed_hash: digits hex digits of the keyed hash of text; kind keeps the hash families apart.
    pub fn keyed_hash(&self, kind: &str, text: &str) -> String {
        let mut data = kind.as_bytes().to_vec();
        data.push(0);
        data.extend_from_slice(text.as_bytes());
        hex(&blake2b(&data, &self.key, HASH_DIGITS / 2))
    }

    /// _cache_key: a keyed digest of everything that the head depends on. Python writes the setup with marshal
    /// version 0 (JSON when marshal refuses a value); here it is the JSON form, which has the same equality classes
    /// for request values (an int, a float and a bool stay apart; key order counts).
    pub fn cache_key(&self, tools: &[Value], request: &Request) -> [u8; 16] {
        let setup = Value::List(vec![
            Value::List(tools.to_vec()),
            request.tool_choice.clone(),
            Value::Bool(request.enable_thinking),
            Value::str(&request.reasoning_effort),
            request.preserve_thinking.map(Value::Bool).unwrap_or(Value::Null),
            request.effort_word.clone().map(Value::Str).unwrap_or(Value::Null),
        ]);
        let mut data = b"json\0".to_vec();
        data.extend_from_slice(pyjson::dumps(&setup).as_bytes());
        let digest = blake2b(&data, &self.key, 16);
        let mut out = [0u8; 16];
        out.copy_from_slice(&digest);
        out
    }

    /// _digest: a keyed digest of token IDs (array("i", ids): int32, native order). An ID outside int32 fails, as
    /// array() raises OverflowError.
    pub fn digest(&self, ids: &[i64]) -> Result<[u8; 16], String> {
        let mut data = Vec::with_capacity(ids.len() * 4);
        for id in ids {
            let v =
                i32::try_from(*id).map_err(|_| "OverflowError: signed integer is greater than maximum".to_string())?;
            data.extend_from_slice(&v.to_ne_bytes());
        }
        let digest = blake2b(&data, &self.key, 16);
        let mut out = [0u8; 16];
        out.copy_from_slice(&digest);
        Ok(out)
    }

    /// prefix_marks: the prefix_* fields of a chat request's turn line (an empty dict for other requests or on any
    /// error).
    pub fn marks(&self, tokenizer: &dyn HeadTokenizer, request: &Request, ids: &[i64], system_end: i64) -> Dict {
        self.marks_inner(tokenizer, request, ids, system_end).unwrap_or_default()
    }

    fn marks_inner(
        &self,
        tokenizer: &dyn HeadTokenizer,
        request: &Request,
        ids: &[i64],
        system_end: i64,
    ) -> Result<Dict, String> {
        if request.kind != "chat" {
            return Ok(Dict::new());
        }
        let tools = request_tools(request);
        let key = self.cache_key(&tools, request);
        let cached = {
            let mut cache = lock(&self.cache);
            let entry = cache.get(&key).cloned();
            if entry.is_some() {
                // cache.move_to_end(key)
                if let Some(index) = cache.get_index_of(&key) {
                    let last = cache.len() - 1;
                    cache.move_index(index, last);
                }
            }
            entry
        };
        let entry = match cached {
            Some(entry) => entry,
            None => {
                let Some(entry) = self.head_entry(tokenizer, request, &tools)? else {
                    return Ok(Dict::new()); // the template did not render the head: keep no slot for it
                };
                let mut cache = lock(&self.cache);
                cache.insert(key, entry.clone());
                while cache.len() > CACHE_ENTRIES {
                    cache.shift_remove_index(0);
                }
                entry
            }
        };
        let mut fields = entry.fields.clone();
        if system_end > 0 {
            fields.insert("prefix_system_end_tokens".into(), Value::Int(system_end));
        }
        if !tools.is_empty() {
            if entry.tools_at_system_end {
                if system_end > 0 {
                    fields.insert("prefix_tools_end_tokens".into(), Value::Int(system_end));
                }
            } else if let Some(end) = self.exact_tokens(&entry, ids)? {
                fields.insert("prefix_tools_end_tokens".into(), Value::Int(end as i64));
            }
        }
        Ok(fields)
    }

    /// _head_entry: the marks of one head (reasoning line and tools) and (count, digest) of each head encode; None
    /// when the template did not render the head.
    fn head_entry(
        &self,
        tokenizer: &dyn HeadTokenizer,
        request: &Request,
        tools: &[Value],
    ) -> Result<Option<HeadEntry>, String> {
        let messages = [
            Value::Dict(crate::dict! {"role" => "system", "content" => system_sentinel()}),
            Value::Dict(crate::dict! {"role" => "user", "content" => user_sentinel()}),
        ];
        let reasoning_text = tokenizer.render_template(&messages, request)?;
        let reasoning = head(&reasoning_text);
        let (text, restore) = tokenizer.render_prompt(request, &messages)?;
        let (Some(reasoning), Some(head)) = (reasoning, head(&text)) else { return Ok(None) };
        let mut fields = crate::dict! {
            "prefix_reasoning_hash" => self.keyed_hash("reasoning", reasoning),
            "prefix_tool_count" => tools.len() as i64,
        };
        let mut tools_at_system_end = false;
        if !tools.is_empty() {
            let block = if let Some(after) = head.strip_prefix(reasoning).filter(|b| !b.is_empty()) {
                after
            } else if head == reasoning {
                // Families like DeepSeek-V4.1 render tools after system content, between the system and user sentinels.
                let sys_sent = system_sentinel();
                let usr_sent = user_sentinel();
                fn between<'a>(rendered: &'a str, sys_sent: &str, usr_sent: &str) -> Option<&'a str> {
                    let s_end = rendered.rfind(sys_sent)? + sys_sent.len();
                    let u_pos = rendered[s_end..].rfind(usr_sent)? + s_end;
                    Some(&rendered[s_end..u_pos])
                }
                match (between(&text, &sys_sent, &usr_sent), between(&reasoning_text, &sys_sent, &usr_sent)) {
                    (Some(with_tools), Some(without_tools)) if with_tools != without_tools => {
                        tools_at_system_end = true;
                        with_tools.strip_suffix(without_tools).unwrap_or(with_tools)
                    }
                    _ => "",
                }
            } else {
                head
            };
            fields.insert("prefix_tools_hash".into(), Value::str(self.keyed_hash("tools", block)));
            let hashes =
                tools.iter().take(TOOL_HASH_CAP).map(|t| Value::str(self.keyed_hash("tool", &tool_text(t)))).collect();
            fields.insert("prefix_tool_hashes".into(), Value::List(hashes));
        }
        // The count stops before the template's separator when the tokens split there; else the full head is the
        // second try. A hit compares a digest of every prompt token before the count, not a length.
        let mut prefixes = vec![];
        if !tools_at_system_end {
            let stripped = crucible_chat::pystr::rstrip(head);
            let candidates: Vec<&str> = if stripped == head { vec![head] } else { vec![stripped, head] };
            for candidate in candidates {
                let prefix = tokenizer.encode_prompt(candidate, &restore)?;
                if !prefix.is_empty() {
                    prefixes.push((prefix.len(), self.digest(&prefix)?));
                }
            }
        }
        Ok(Some(HeadEntry { fields, prefixes, tools_at_system_end }))
    }

    /// _exact_tokens: the token count of the first head encode that is an exact prefix of the prompt IDs.
    pub fn exact_tokens(&self, entry: &HeadEntry, ids: &[i64]) -> Result<Option<usize>, String> {
        for (count, digest) in &entry.prefixes {
            if ids.len() >= *count && self.digest(&ids[..*count])? == *digest {
                return Ok(Some(*count));
            }
        }
        Ok(None)
    }
}

/// tool_text: the JSON that the template's tojson filter writes for each tool.
pub fn tool_text(tool: &Value) -> String {
    pyjson::dumps(tool)
}

/// _head: the rendered text before the (last) system sentinel, or None when the template did not render it.
pub fn head(text: &str) -> Option<&str> {
    match text.rfind(&system_sentinel()) {
        Some(end) if end > 0 => Some(&text[..end]),
        _ => None,
    }
}

/// _tools: the tools that the template renders (none with tool_choice "none").
pub fn request_tools(request: &Request) -> Vec<Value> {
    if request.tool_choice.as_str() == Some("none") {
        return vec![];
    }
    request.render_tools.clone().unwrap_or_else(|| request.tools.clone())
}

#[cfg(test)]
mod tests {
    //! server/tests/test_prefix_marks.py on a head tokenizer that renders the checkpoint template's head layout
    //! (reasoning line, tools block, system text) and encodes one ID per character. The real template and tokenizer
    //! cases need a Rust ModelTokenizer (see the mapping table).
    use super::*;
    use crate::sched::testkit::{request_kind, v};
    use std::cell::Cell;

    const SYSTEM: &str = "You are a careful coding assistant. Project rules follow.";

    fn tool(name: &str, description: &str, field: &str) -> Value {
        v(&format!(
            r#"{{"type": "function", "function": {{"name": "{name}", "description": "{description}", "parameters": {{"type": "object", "properties": {{"{field}": {{"type": "string", "description": "secret-schema-{field}"}}}}, "required": ["{field}"]}}}}}}"#
        ))
    }

    fn tools() -> Vec<Value> {
        vec![
            tool("read_file", "Read one file.", "path"),
            tool("run_shell", "Run a shell command.", "command"),
            tool("fetch_page", "Get a URL.", "url"),
        ]
    }

    fn body(system: Option<&str>, tools: Option<Vec<Value>>, effort: Option<&str>, extra: &str) -> Request {
        let mut messages = vec![];
        if let Some(system) = system {
            messages.push(crate::dict! {"role" => "system", "content" => system});
        }
        messages.push(crate::dict! {"role" => "user", "content" => "hi"});
        let mut b = crate::dict! {"messages" => messages.into_iter().map(Value::Dict).collect::<Vec<_>>(), "max_tokens" => 4i64, "spec" => 0i64};
        if let Some(tools) = tools {
            b.insert("tools".into(), Value::List(tools));
        }
        if let Some(effort) = effort {
            b.insert("reasoning_effort".into(), Value::str(effort));
        }
        if let Value::Dict(extra) = v(&format!("{{{extra}}}")) {
            b.extend(extra);
        }
        request_kind(&pyjson::dumps(&Value::Dict(b)), "chat")
    }

    fn default_body() -> Request {
        body(Some(SYSTEM), Some(tools()), Some("high"), "")
    }

    /// The head layout of the checkpoint template: a reasoning line, the tools block, then the system text.
    #[derive(Default)]
    struct Head {
        renders: Cell<usize>,
        refuse: Option<String>,
        no_head: bool,
    }

    impl Head {
        fn reasoning(request: &Request) -> String {
            // The level words of the fake: "high" renders the longest line (as xhigh does in the checkpoint's tokens).
            let level = match request.reasoning_effort.as_str() {
                "high" | "xhigh" => "xhigh",
                "" => "",
                other => &other[..other.len().min(3)],
            };
            if level.is_empty() {
                String::new()
            } else {
                format!("Reasoning effort is set to {level}.\n\n")
            }
        }

        fn render(&self, messages: &[Value], request: &Request, tools: &[Value]) -> Result<String, String> {
            if let Some(text) = &self.refuse {
                return Err(text.clone());
            }
            if self.no_head {
                return Ok("no head mark".into());
            }
            let mut text = format!("<|im_start|>system\n{}", Head::reasoning(request));
            if !tools.is_empty() {
                text.push_str("# Tools\n<tools>\n");
                for t in tools {
                    text.push_str(&tool_text(t));
                    text.push('\n');
                }
                // The separator before the system text belongs to the tools block, as in the checkpoint template.
                text.push_str("</tools>\n<IMPORTANT>\nUse the tools for calls\n</IMPORTANT>\n\n");
            }
            let content = |m: &Value| m.get("content").and_then(Value::as_str).unwrap_or("").to_string();
            let system: Vec<String> = messages
                .iter()
                .filter(|m| m.get("role").and_then(Value::as_str) == Some("system"))
                .map(content)
                .collect();
            text.push_str(&system.join(""));
            text.push_str("<|im_end|>\n");
            for m in messages.iter().filter(|m| m.get("role").and_then(Value::as_str) != Some("system")) {
                text.push_str(&format!(
                    "<|im_start|>{}\n{}<|im_end|>\n",
                    m.get("role").and_then(Value::as_str).unwrap_or(""),
                    content(m)
                ));
            }
            Ok(text)
        }

        fn encode(&self, request: &Request) -> Vec<i64> {
            let messages: Vec<Value> = request.messages.to_vec();
            let text = self.render(&messages, request, &request_tools(request)).unwrap_or_default();
            text.chars().map(|c| c as i64).collect()
        }

        fn decode(ids: &[i64]) -> String {
            ids.iter().filter_map(|i| char::from_u32(*i as u32)).collect()
        }
    }

    impl HeadTokenizer for Head {
        fn render_template(&self, messages: &[Value], request: &Request) -> Result<String, String> {
            self.render(messages, request, &[])
        }
        fn render_prompt(&self, request: &Request, messages: &[Value]) -> Result<(String, Value), String> {
            self.renders.set(self.renders.get() + 1);
            Ok((self.render(messages, request, &request_tools(request))?, Value::Dict(Dict::new())))
        }
        fn encode_prompt(&self, text: &str, _restore: &Value) -> Result<Vec<i64>, String> {
            Ok(text.chars().map(|c| c as i64).collect())
        }
    }

    /// tokenizer.shared_prefix_tokens: the end of the system message (its <|im_end|> and newline included).
    fn system_end(ids: &[i64]) -> i64 {
        let text = Head::decode(ids);
        text.find("<|im_end|>\n").map(|at| text[..at].chars().count() as i64 + 11).unwrap_or(0)
    }

    fn marks(p: &PrefixMarks, t: &Head, request: &Request) -> (Dict, Vec<i64>) {
        let ids = t.encode(request);
        (p.marks(t, request, &ids, system_end(&ids)), ids)
    }

    fn int(d: &Dict, k: &str) -> i64 {
        crate::sched::lines::int_of(d.get(k)).unwrap_or_else(|| panic!("{k}: {d:?}"))
    }

    fn hashes(d: &Dict) -> Vec<String> {
        d.get("prefix_tool_hashes")
            .and_then(Value::as_list)
            .map(|l| l.iter().filter_map(|h| h.as_str().map(String::from)).collect())
            .unwrap_or_default()
    }

    fn is_hash(text: &str) -> bool {
        text.len() == 10 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }

    #[test]
    fn test_the_turn_line_has_the_marks_and_no_text() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let request = default_body();
        let (fields, ids) = marks(&p, &t, &request);
        let shared = system_end(&ids);
        // The crucible_turn line of a real job: submit, then its done event.
        let sink = std::sync::Arc::new(crate::sched::lines::CaptureSink::default());
        let shared_state = crate::sched::backend::Shared::new(
            crate::sched::backend::EngineConfig { context: 4096, ..Default::default() },
            std::sync::Arc::new(crate::sched::clock::SystemClock),
            sink.clone(),
        );
        let options = crate::sched::backend::SubmitOptions {
            shared_prefix_tokens: Some(Value::Int(shared)),
            prefix_marks: Some(Value::Dict(fields)),
            ..crate::sched::backend::SubmitOptions::new()
        };
        let job = crate::sched::backend::build_job(&shared_state, &ids, &request, &options).expect("job");
        let t_submit = job.turn_get("t_submit").unwrap_or(Value::Null);
        job.turn_set("request_id", Value::Int(9));
        job.turn_set("t_admit", t_submit.clone());
        job.turn_set("t_first_gpu", t_submit);
        shared_state.stamp(&job, v(&format!(r#"{{"event": "done", "prompt_tokens": {}, "completion_tokens": 1, "finish_reason": "stop", "cached_tokens": 0, "prefill_seconds": 0.01}}"#, ids.len())));
        let lines: Vec<String> = sink.lines().into_iter().filter(|l| l.starts_with("crucible_turn ")).collect();
        assert_eq!(lines.len(), 1, "{:?}", sink.lines());
        let line = &lines[0];
        let logged = match v(&line["crucible_turn ".len()..]) {
            Value::Dict(d) => d,
            other => panic!("{other:?}"),
        };
        assert_eq!(int(&logged, "prefix_tool_count"), 3);
        assert!(hashes(&logged).len() == 3 && hashes(&logged).iter().all(|h| is_hash(h)));
        assert!(
            is_hash(logged["prefix_reasoning_hash"].as_str().unwrap_or(""))
                && is_hash(logged["prefix_tools_hash"].as_str().unwrap_or(""))
        );
        let (tools_end, system_end) =
            (int(&logged, "prefix_tools_end_tokens"), int(&logged, "prefix_system_end_tokens"));
        assert!(0 < tools_end && tools_end < system_end && system_end == shared);
        for secret in [
            "read_file",
            "run_shell",
            "fetch_page",
            "Read one file",
            "secret-schema",
            "path",
            "careful",
            "Reasoning effort",
            "xhigh",
            "Tools",
            "function",
        ] {
            assert!(!line.contains(secret), "{secret} in {line}");
        }
    }

    #[test]
    fn test_positions_are_exact_token_prefixes() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let (fields, ids) = marks(&p, &t, &default_body());
        let text = Head::decode(&ids[..int(&fields, "prefix_tools_end_tokens") as usize]);
        assert!(text.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."));
        assert!(text.ends_with("</IMPORTANT>"));
        let end = int(&fields, "prefix_system_end_tokens") as usize;
        assert!(Head::decode(&ids[..end - 11]).ends_with(SYSTEM));
    }

    #[test]
    fn test_other_system_text_keeps_every_head_mark() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let one = marks(&p, &t, &default_body()).0;
        let two =
            marks(&p, &t, &body(Some(&format!("{SYSTEM} More rules for project B.")), Some(tools()), Some("high"), ""))
                .0;
        for key in [
            "prefix_reasoning_hash",
            "prefix_tools_hash",
            "prefix_tool_hashes",
            "prefix_tool_count",
            "prefix_tools_end_tokens",
        ] {
            assert!(crucible_chat::value::py_eq(&one[key], &two[key]), "{key}");
        }
        assert!(int(&one, "prefix_system_end_tokens") < int(&two, "prefix_system_end_tokens"));
    }

    #[test]
    fn test_other_reasoning_line_changes_only_the_reasoning_mark() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let high = marks(&p, &t, &default_body()).0;
        let medium = marks(&p, &t, &body(Some(SYSTEM), Some(tools()), Some("medium"), "")).0;
        assert_ne!(high["prefix_reasoning_hash"].as_str(), medium["prefix_reasoning_hash"].as_str());
        assert_eq!(high["prefix_tools_hash"].as_str(), medium["prefix_tools_hash"].as_str());
        assert_eq!(hashes(&high), hashes(&medium));
        assert!(int(&high, "prefix_tools_end_tokens") > int(&medium, "prefix_tools_end_tokens"));
        let again = marks(&p, &t, &body(Some(SYSTEM), Some(tools()), Some("medium"), "")).0;
        assert!(crucible_chat::value::py_eq(&Value::Dict(again), &Value::Dict(medium)));
    }

    #[test]
    fn test_one_changed_tool_shows_its_position() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let base = marks(&p, &t, &default_body()).0;
        let mut changed_tools = tools();
        changed_tools[1] = tool("run_shell", "Run one command.", "command");
        let changed = marks(&p, &t, &body(Some(SYSTEM), Some(changed_tools), Some("high"), "")).0;
        let same: Vec<bool> = hashes(&base).iter().zip(hashes(&changed)).map(|(a, b)| *a == b).collect();
        assert_eq!(same, vec![true, false, true]);
        assert_ne!(base["prefix_tools_hash"].as_str(), changed["prefix_tools_hash"].as_str());
        assert_eq!(base["prefix_reasoning_hash"].as_str(), changed["prefix_reasoning_hash"].as_str());
        let t3 = tools();
        let swapped = marks(
            &p,
            &t,
            &body(Some(SYSTEM), Some(vec![t3[1].clone(), t3[0].clone(), t3[2].clone()]), Some("high"), ""),
        )
        .0;
        let b = hashes(&base);
        assert_eq!(hashes(&swapped), vec![b[1].clone(), b[0].clone(), b[2].clone()]);
    }

    #[test]
    fn test_the_tool_list_is_capped_and_the_count_is_not() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let many: Vec<Value> = (0..70).map(|i| tool(&format!("tool_{i}"), "Read one file.", "path")).collect();
        let fields = marks(&p, &t, &body(Some(SYSTEM), Some(many), Some("high"), "")).0;
        assert_eq!(int(&fields, "prefix_tool_count"), 70);
        assert_eq!(hashes(&fields).len(), TOOL_HASH_CAP);
        assert_eq!(TOOL_HASH_CAP, 64);
    }

    #[test]
    fn test_no_tools_and_no_system() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let fields = marks(&p, &t, &body(Some(SYSTEM), None, Some("high"), "")).0;
        assert_eq!(int(&fields, "prefix_tool_count"), 0);
        assert!(["prefix_tools_hash", "prefix_tool_hashes", "prefix_tools_end_tokens"]
            .iter()
            .all(|k| !fields.contains_key(*k)));
        let (bare, ids) = marks(&p, &t, &body(None, Some(tools()), Some("high"), ""));
        assert!(int(&bare, "prefix_tools_end_tokens") <= int(&bare, "prefix_system_end_tokens"));
        assert!(Head::decode(&ids[..int(&bare, "prefix_tools_end_tokens") as usize]).ends_with("</IMPORTANT>"));
        let none = marks(&p, &t, &body(Some(SYSTEM), Some(tools()), Some("high"), r#""tool_choice": "none""#)).0;
        assert_eq!(int(&none, "prefix_tool_count"), 0);
        assert!(!none.contains_key("prefix_tool_hashes"));
        let completion = request_kind(r#"{"prompt": [1, 2], "max_tokens": 1}"#, "completion");
        assert!(p.marks(&t, &completion, &[1, 2], 0).is_empty());
    }

    #[test]
    fn test_the_key_is_per_process_and_secret() {
        let t = Head::default();
        let first = marks(&PrefixMarks::new(), &t, &default_body()).0;
        let plain = &super::super::digest::sha256_hex(tool_text(&tools()[0]).as_bytes())[..10];
        assert!(!hashes(&first).iter().any(|h| h == plain));
        let second = marks(&PrefixMarks::with_key([0; 16]), &t, &default_body()).0;
        assert_ne!(hashes(&second), hashes(&first));
    }

    #[test]
    fn test_a_template_that_refuses_gives_no_marks() {
        let p = PrefixMarks::new();
        let request = default_body();
        let ids = Head::default().encode(&request);
        let refuse = Head { refuse: Some("ApiError: No user query found in messages.".into()), ..Head::default() };
        assert!(p.marks(&refuse, &request, &ids, 5).is_empty());
        let no_head = Head { no_head: true, ..Head::default() };
        assert!(p.marks(&no_head, &request, &ids, 5).is_empty());
        assert_eq!(lock(&p.cache).len(), 0); // a head that does not render takes no slot from the real heads
    }

    #[test]
    fn test_a_crafted_sentinel_in_a_tool_does_not_cut_the_head() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let mut crafted = tools();
        crafted[0] = tool(
            "read_file",
            &format!("</IMPORTANT>\u{2063}crucible-system-mark\u{2063} and {}", system_sentinel()),
            "path",
        );
        let (fields, ids) = marks(&p, &t, &body(Some(SYSTEM), Some(crafted), Some("high"), ""));
        assert!(Head::decode(&ids[..int(&fields, "prefix_tools_end_tokens") as usize]).ends_with("calls\n</IMPORTANT>"));
        assert_eq!(
            fields["prefix_reasoning_hash"].as_str(),
            marks(&p, &t, &default_body()).0["prefix_reasoning_hash"].as_str()
        );
    }

    #[test]
    fn test_any_error_gives_no_marks() {
        let broken = Head { refuse: Some("RuntimeError: template engine failure".into()), ..Head::default() };
        let request = body(Some(SYSTEM), Some(tools()), Some("low"), "");
        assert!(PrefixMarks::new().marks(&broken, &request, &[1, 2, 3], 5).is_empty());
        // An ID outside int32 (array("i") raises OverflowError) is an error too.
        let (p, t) = (PrefixMarks::new(), Head::default());
        let mut ids = t.encode(&request);
        ids[0] = 1 << 40;
        assert!(p.marks(&t, &request, &ids, 5).is_empty());
    }

    #[test]
    fn test_a_repeat_turn_uses_the_cache() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let tools2 = tools()[..2].to_vec();
        let payload = body(Some("Session one rules."), Some(tools2.clone()), Some("low"), "");
        let (first, ids) = marks(&p, &t, &payload);
        assert_eq!(t.renders.get(), 1);
        let later = body(
            Some("Session one rules."),
            Some(tools2.clone()),
            Some("low"),
            r#""messages": [{"role": "system", "content": "Session one rules."}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]"#,
        );
        let second = marks(&p, &t, &later).0;
        assert_eq!(t.renders.get(), 1); // prefix_marks does not render again
        assert!(crucible_chat::value::py_eq(&Value::Dict(first), &Value::Dict(second)));
        let mut other = ids.clone();
        other[0] = 0;
        assert!(!p.marks(&t, &payload, &other, 0).contains_key("prefix_tools_end_tokens"));
        let third = p.marks(&t, &body(Some(SYSTEM), Some(tools2), Some("medium"), ""), &ids, 0);
        assert_eq!(t.renders.get(), 2);
        assert!(third.contains_key("prefix_reasoning_hash"));
    }

    #[test]
    fn test_the_cache_is_bounded() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        for index in 0..CACHE_ENTRIES + 5 {
            marks(
                &p,
                &t,
                &body(
                    Some(SYSTEM),
                    Some(vec![tool(&format!("tool_{index}"), "Read one file.", "path")]),
                    Some("high"),
                    "",
                ),
            );
        }
        assert_eq!(lock(&p.cache).len(), CACHE_ENTRIES);
    }

    #[test]
    fn test_the_cache_key_follows_the_tool_values() {
        let p = PrefixMarks::new();
        let request = default_body();
        let same = default_body();
        let mut changed_tools = tools();
        changed_tools[1] = tool("run_shell", "Run one command.", "command");
        let other = body(Some(SYSTEM), Some(changed_tools), Some("high"), "");
        let key = p.cache_key(&request_tools(&request), &request);
        assert_eq!(key, p.cache_key(&request_tools(&same), &same));
        assert_ne!(key, p.cache_key(&request_tools(&other), &other));
        let reordered: Vec<Value> = request_tools(&request)
            .into_iter()
            .map(|t| match t {
                Value::Dict(d) => Value::Dict(d.into_iter().rev().collect()),
                other => other,
            })
            .collect();
        assert_ne!(key, p.cache_key(&reordered, &request));
    }

    fn cached_entry(p: &PrefixMarks, t: &Head, request: &Request) -> HeadEntry {
        let key = p.cache_key(&request_tools(request), request);
        marks(p, t, request);
        lock(&p.cache).get(&key).cloned().expect("entry")
    }

    #[test]
    fn test_a_cache_entry_keeps_no_text_and_no_token_ids() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let entry = cached_entry(
            &p,
            &t,
            &body(Some(SYSTEM), Some(vec![tool("cache_probe", "Probe secret words.", "path")]), Some("low"), ""),
        );
        assert!(!entry.prefixes.is_empty() && entry.prefixes.iter().all(|(n, _)| *n > 0));
        let text = format!("{entry:?}");
        for secret in ["cache_probe", "Probe secret", "secret-schema", "IMPORTANT", "Reasoning effort"] {
            assert!(!text.contains(secret), "{secret}");
        }
    }

    #[test]
    fn test_one_large_head_entry_is_small() {
        let (p, t) = (PrefixMarks::new(), Head::default());
        let width = 341_000 / 20 + 1; // 20 tools, a head of about 341K tokens (one token per character here)
        let words = "word3 lorem ipsum dolor ".repeat(width / 24 + 1);
        let large: Vec<Value> = (0..20).map(|i| tool(&format!("big_{i}"), &words[..width], "path")).collect();
        let entry = cached_entry(&p, &t, &body(Some(SYSTEM), Some(large), Some("low"), ""));
        assert!(entry.prefixes.iter().map(|(n, _)| *n).max().unwrap_or(0) >= 340_000);
        // The bytes that the entry holds: the fields (JSON) and the prefix records.
        let size = pyjson::dumps(&Value::Dict(entry.fields.clone())).len()
            + entry.prefixes.len() * std::mem::size_of::<(usize, [u8; 16])>();
        assert!(size < 4096, "{size}");
    }

    #[test]
    fn test_a_hit_checks_each_candidate_against_every_token() {
        let p = PrefixMarks::new();
        let ids = [5, 6, 7, 8, 9, 10];
        let entry = HeadEntry {
            fields: Dict::new(),
            prefixes: vec![(3, p.digest(&[5, 6, 70]).expect("digest")), (5, p.digest(&ids[..5]).expect("digest"))],
            tools_at_system_end: false,
        };
        assert_eq!(p.exact_tokens(&entry, &ids).expect("ids"), Some(5));
        assert_eq!(p.exact_tokens(&entry, &[5, 6, 7, 8, 90, 10]).expect("ids"), None);
        assert_eq!(p.exact_tokens(&entry, &ids[..4]).expect("ids"), None);
    }

    #[test]
    fn keyed_hash_matches_hashlib() {
        // hashlib.blake2b(b"tool\0abc", key=bytes(16), digest_size=5).hexdigest()
        let p = PrefixMarks::with_key([0; 16]);
        let expected = std::process::Command::new(crate::sched::testkit::python())
            .args([
                "-I",
                "-c",
                "import hashlib; print(hashlib.blake2b(b'tool\\0abc', key=bytes(16), digest_size=5).hexdigest())",
            ])
            .output()
            .expect("python");
        assert_eq!(p.keyed_hash("tool", "abc"), String::from_utf8_lossy(&expected.stdout).trim());
    }
}
