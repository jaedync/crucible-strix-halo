//! The options of server/__main__.py main(): the ArgumentParser of the Python server, action by action (the table was
//! made from the Python parser's _actions, so the names, defaults, metavars, choices and help texts are the same),
//! the type functions (int, float, Path, listen_address), and the typed namespace (Args).
use super::argparse::{Action, Arg, Conv, Kind, Namespace, Parser};
use super::ip::{ip_address, Ip};

pub const DESCRIPTION: &str = "Temporary local Crucible server (default 127.0.0.1:8790)";

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

/// The digits of int() and float() with "_" only between two digits; the text without the underscores.
fn digits_with_underscores(text: &str) -> Option<String> {
    let b: Vec<char> = text.chars().collect();
    for (i, c) in b.iter().enumerate() {
        if *c == '_' && !(i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).is_some_and(|n| n.is_ascii_digit())) {
            return None;
        }
    }
    Some(text.replace('_', ""))
}

/// int(text) in base 10 (ASCII digits; a value beyond 64 bits keeps the sign at the i64 limit).
pub fn to_int(text: &str) -> Result<Arg, Conv> {
    let t = text.trim();
    let (negative, body) = match t.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let body = digits_with_underscores(body).ok_or(Conv::Type("int"))?;
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Conv::Type("int"));
    }
    let value: i128 = body
        .trim_start_matches('0')
        .parse::<i128>()
        .unwrap_or(if body.trim_start_matches('0').is_empty() { 0 } else { i128::MAX });
    let value = if negative { -value } else { value };
    Ok(Arg::Int(value.clamp(i64::MIN as i128, i64::MAX as i128) as i64))
}

/// float(text)
pub fn to_float(text: &str) -> Result<Arg, Conv> {
    let t = text.trim();
    let lower = t.to_ascii_lowercase();
    let unsigned = lower.trim_start_matches(['+', '-']);
    if lower.len() - unsigned.len() > 1 {
        return Err(Conv::Type("float"));
    }
    let negative = lower.starts_with('-');
    let special = match unsigned {
        "inf" | "infinity" => Some(f64::INFINITY),
        "nan" => Some(f64::NAN),
        _ => None,
    };
    if let Some(v) = special {
        return Ok(Arg::Float(if negative { -v } else { v }));
    }
    let body = digits_with_underscores(unsigned).ok_or(Conv::Type("float"))?;
    let ok = !body.is_empty()
        && body.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | '+' | '-'))
        && body.chars().any(|c| c.is_ascii_digit());
    if !ok {
        return Err(Conv::Type("float"));
    }
    let value: f64 = body.parse().map_err(|_| Conv::Type("float"))?;
    Ok(Arg::Float(if negative { -value } else { value }))
}

/// str(pathlib.Path(text)) on POSIX: repeated and trailing slashes and "." parts go; "" is ".".
pub fn normalize_path(text: &str) -> String {
    let root = if text.starts_with("//") && !text.starts_with("///") {
        "//"
    } else if text.starts_with('/') {
        "/"
    } else {
        ""
    };
    let parts: Vec<&str> = text.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    let joined = format!("{root}{}", parts.join("/"));
    if joined.is_empty() {
        ".".into()
    } else {
        joined
    }
}

pub fn to_path(text: &str) -> Result<Arg, Conv> {
    Ok(Arg::Str(normalize_path(text)))
}

/// listen_address: an IPv4 or IPv6 literal. A host name is refused, so the address never comes from a lookup.
pub fn to_address(text: &str) -> Result<Arg, Conv> {
    match (!text.contains('%')).then(|| ip_address(text)).flatten() {
        Some(_) => Ok(Arg::Str(text.into())),
        None => Err(Conv::Message(format!(
            "{} is not an IPv4 or IPv6 address literal (host names and scope ids are not accepted)",
            crucible_chat::qwen4::py_repr(&crucible_chat::Value::str(text))
        ))),
    }
}

/// The parser of main() (argparse.ArgumentParser(description=...) and its add_argument calls).
pub fn parser(prog: &str, version: &str, columns: usize) -> Parser {
    let mut p = Parser::new(prog, DESCRIPTION, &format!("crucible {version}"), columns);
    for a in actions() {
        p.add(a);
    }
    p.add(Action {
        option_strings: vec!["--pd-config".into()],
        dest: "pd_config".into(),
        kind: Kind::Store,
        convert: None,
        choices: None,
        default: Arg::None,
        default_is_str: false,
        metavar: Some("FILE".into()),
        help: Some("Experimental remote prefill settings (JSON). Disabled by default.".into()),
        required: false,
    });
    p
}

// The wire sentinel is reserved for the word, never a negative numeric input.
pub(crate) const UNLIMITED_WRITE_GIB: i64 = -1;

fn daily_write_limit(text: &str) -> Result<Arg, Conv> {
    if text.eq_ignore_ascii_case("unlimited") {
        return Ok(Arg::Int(UNLIMITED_WRITE_GIB));
    }
    if text.trim().starts_with('-') {
        return Err(Conv::Message("expected 0..65536 or unlimited".into()));
    }
    match to_int(text) {
        Ok(n @ Arg::Int(0..=65536)) => Ok(n),
        _ => Err(Conv::Message("expected 0..65536 or unlimited".into())),
    }
}

fn non_negative_int(text: &str) -> Result<Arg, Conv> {
    if text.trim().starts_with('-') {
        return Err(Conv::Message("expected a non-negative integer".into()));
    }
    to_int(text)
}

fn actions() -> Vec<Action> {
    vec![
        Action {
            option_strings: vec![],
            dest: "checkpoint".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: None,
            required: true,
        },
        Action {
            option_strings: vec!["--version".into()],
            dest: "version".into(),
            kind: Kind::Version,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("show program's version number and exit".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--update-check".into()],
            dest: "update_check".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Check GitHub for a newer release at startup (off by default). CRUCIBLE_UPDATE_CHECK=1 does the same.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--no-update-check".into()],
            dest: "no_update_check".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Do not ask GitHub for a newer release at start. CRUCIBLE_NO_UPDATE_CHECK=1 does the same.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--engine".into()],
            dest: "engine".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: None,
            required: false,
        },
        Action {
            option_strings: vec!["--hy4-engram".into()],
            dest: "hy4_engram".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("a K4-MC Hy4-flash pack: the folder with the kusuriya Engram tables (the engine's --engram)".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--hy4-view".into()],
            dest: "hy4_view".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["k8-compact", "k6-compact"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("a K4-MC Hy4-flash pack: the view (default k8-compact; the engine's --view)".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--ctx".into()],
            dest: "ctx".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Context tokens of each slot (default 262144, the highest context without YaRN; 32768 for a Hy4-flash checkpoint). Above the native RoPE context (262144 for Flash-Next, 1048576 for Qwen4), YaRN is on. When the layout does not fit the free memory, the memory fit (--fit) can start a lower --ctx.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--kv-cache-dtype".into()],
            dest: "kv_cache_dtype".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["fp16", "q8", "q8-q4_1"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("QSA K/V cache storage dtype (maps to CRUCIBLE_QSA_KV_QUANT): fp16 (default, 2048 B/pos), q8 (inline Q8_0-g32, 1088 B/pos; recommended compressed floor for coding), or q8-q4_1 (hybrid Q8_0-g32 K + affine Q4_1-g32 V, 864 B/pos, -58% QSA KV RAM; trades V precision for maximum concurrency and context; see docs/LONG_CONTEXT.md). CRUCIBLE_EXACT=1 forces fp16.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--moe-top-k".into()],
            dest: "moe_top_k".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Override MoE active experts per token at runtime (maps to CRUCIBLE_MOE_TOP_K; default: checkpoint native top_k). Valid range 1..min(num_experts, 32).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--moe-alpha-norm".into()],
            dest: "moe_alpha_norm".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Enable Ebing & Glavas (arXiv:2612.13386 Eq. 4) per-token MoE alpha_norm (maps to CRUCIBLE_MOE_ALPHA_NORM=1): preserves native top-k denominator Z_k when --moe-top-k overrides active experts.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--dsv41-expert-cache".into()],
            dest: "dsv41_expert_cache".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("MIB".into()),
            help: Some("DeepSeek-V4.1-Flash runtime routed-expert streaming cache in MiB (omitted or 0: all experts resident; minimum 512). Routed experts stay in an NVMe sidecar and a bounded UMA cache holds the active working set.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--dsv41-expert-store".into()],
            dest: "dsv41_expert_store".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("DIR".into()),
            help: Some("DeepSeek-V4.1-Flash routed-expert sidecar directory (default: <checkpoint>-expert-sidecar). Requires --dsv41-expert-cache.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--dsv41-expert-trace".into()],
            dest: "dsv41_expert_trace".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Print one stderr line per MoE layer for DeepSeek-V4.1-Flash routed-expert streaming (hits, misses, evictions, load time). Requires --dsv41-expert-cache.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--model-id".into()],
            dest: "model_id".into(),
            kind: Kind::Store,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Model ID returned by GET /v1/models (default: the detected model name, or crucible when unknown).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--model-name".into()],
            dest: "model_name".into(),
            kind: Kind::Store,
            convert: None,
            choices: None,
            default: Arg::Str("".into()),
            default_is_str: true,
            metavar: None,
            help: None,
            required: false,
        },
        Action {
            option_strings: vec!["--host".into()],
            dest: "host".into(),
            kind: Kind::Store,
            convert: Some(to_address),
            choices: None,
            default: Arg::Str("127.0.0.1".into()),
            default_is_str: true,
            metavar: Some("ADDRESS".into()),
            help: Some("Bind address: an IPv4 or IPv6 literal (default 127.0.0.1). An address that is not private needs --api-key-file, including 0.0.0.0, :: and IPv4-mapped addresses. A private LAN address starts without a key, with a warning. Use --allowed-host and a firewall too.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--api-key-file".into()],
            dest: "api_key_file".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("PATH".into()),
            help: Some("An absolute path of a file that holds the API key (one key of 32 to 256 characters). Every request but GET /health then needs it: Authorization: Bearer KEY or x-api-key: KEY. The file must be a regular file of the server user with mode 0600 (exit 78 otherwise). The key is read once at start: to change it, replace the file and restart. ./crucible setup --bind ADDRESS makes the file.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--port".into()],
            dest: "port".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::Int(8790),
            default_is_str: false,
            metavar: None,
            help: Some("Port (default 8790).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--streams".into()],
            dest: "streams".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: Some(strings(&[
                "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
            ])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Batch slots (default 1). The batched stack serves every request, including speculation.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--fit".into()],
            dest: "fit".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["auto", "off"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Memory fit at start of the batched server (default auto): when the layout does not fit the free memory, the engine starts with a smaller conversation cache, then fewer --streams at the same --ctx, then (with one slot) a lower --ctx, and prints one line that says why. Tokens do not change. off: a layout that does not fit stops the start (exit 4). Not with --serial.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--serial".into()],
            dest: "serial".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Serve with the serial worker: one request at a time, in a FIFO queue. It accepts draft_head full, draft_adapt 1 and draft_q 0. Not with --streams.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--conversation-cache-mib".into()],
            dest: "conversation_cache_mib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("MiB".into()),
            help: Some(format!(
                "Host memory for conversation snapshots in MiB. {} use 0 with the shared KV pool and 2048 with serial or fixed slots. {} use a unified paged KV pool in batch mode. Set 0 to disable host snapshots. The memory fit can start a smaller cache.",
                super::family::format_family_list(|c| c.kv_pool == super::family::KvPoolKind::QsaPaged),
                super::family::format_family_list(|c| c.kv_pool == super::family::KvPoolKind::AlwaysPaged),
            )),
            required: false,
        },
        Action {
            option_strings: vec!["--prefill".into()],
            dest: "prefill".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: None,
            required: false,
        },
        Action {
            option_strings: vec!["--memory-reserve-gib".into()],
            dest: "memory_reserve_gib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("1..128".into()),
            help: Some("Unified memory reserve in GiB kept free for the OS and host tools. Sets both the start-time admission reserve and the conversation cache host reserve unless --admission-reserve-mib or --host-reserve-mib overrides either one. Batched server only.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--host-reserve-mib".into()],
            dest: "host_reserve_mib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("1024..131072".into()),
            help: Some("Free host memory (MemAvailable less free CMA pages (CmaFree)) that each conversation cache save keeps (default 11264 with the default cache; 8192, the engine's, with an explicit --conversation-cache-mib). On a unified-memory host the GPU uses the same memory.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--prompt-cache-ram-margin-gib".into()],
            dest: "prompt_cache_ram_margin_gib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..128".into()),
            help: Some("Free host RAM headroom in GiB kept for Linux page cache when SSD-streamed PLE tables (CRUCIBLE_PLE_HOST=1) are active (default 14 in crucible serve; 0 disables the PLE margin guard). Respects --host-reserve-mib and --conversation-cache-mib.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--admission-reserve-mib".into()],
            dest: "admission_reserve_mib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("1024..1048576".into()),
            help: Some("Free memory (the smaller of host MemAvailable less free CMA pages (CmaFree) and device free) kept at each start (default 9216 MiB: 8 GiB OS, 512 MiB plans, 512 MiB host part). Batched server only. A low value leaves less memory for the OS; on a unified-memory host the GPU uses the same memory. Cache saves keep --host-reserve-mib separately.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--short-streams".into()],
            dest: "short_streams".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::Int(0),
            default_is_str: false,
            metavar: None,
            help: Some("Batch slots that hold only --short-ctx tokens.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--short-ctx".into()],
            dest: "short_ctx".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::Int(0),
            default_is_str: false,
            metavar: None,
            help: None,
            required: false,
        },
        Action {
            option_strings: vec!["--packed-op".into()],
            dest: "packed_op".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["verify_step", "step"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Batch decode with several sessions: packed verification (default verify_step) or the G6c packed step.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--prefill-interleave".into()],
            dest: "prefill_interleave".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("LAYERS".into()),
            help: Some("Batch mode (default 10): decoders run one pass after every LAYERS layers of another request's prompt chunk (0 = off). Lower values cut the longest token gap and slow the prompt.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--interleave-min-rows".into()],
            dest: "interleave_min_rows".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("ROWS".into()),
            help: Some("Batch mode: a prompt chunk with fewer rows runs without decode passes; it ends within the decode gap (default 300; 0 = passes in every bulk chunk).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--session-replay".into()],
            dest: "session_replay".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: Some(strings(&["0", "1"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Session replay (default 1 with a conversation cache): a later turn resumes from the previous turn's decode-time state when its prompt repeats the generated tokens. Use 0 for the fresh-request path (exact reproduction of a request alone).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--extend-tool-tails".into()],
            dest: "extend_tool_tails".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: Some(strings(&["0", "1"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("With session replay, this defaults to 0 for GLM-5.3-Flash and 1 for other families. After a turn with tool calls, prefill the reply as the next request renders it while the client runs its tools, so that request resumes from the end of the reply. 0 turns it off.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--slot-resume".into()],
            dest: "slot_resume".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: Some(strings(&["0", "1"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Batch serve with session replay (default 1): a turn that repeats the state still on its slot resumes there with no host restore. 0 always restores from the host cache; outputs are the same.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--slot-checkpoints".into()],
            dest: "slot_checkpoints".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: Some(strings(&["0", "1"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Batch serve with session replay (default 1): keep resume points on each slot at a turn's start, last chunk boundary and prompt end, so a turn that leaves the previous output prefills only the rest. 0 turns them off.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--cache-probation".into()],
            dest: "cache_probation".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: Some(strings(&["0", "1"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Batch serve with a conversation cache (default 1): a state that no later request used (for example a one-time summary request) leaves the cache first and never takes the place of a live session's state. Outputs are the same; 0 turns it off.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--kv-idle-shrink-seconds".into()],
            dest: "kv_idle_shrink_seconds".into(),
            kind: Kind::Store,
            convert: Some(to_float),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("SECONDS".into()),
            help: Some("Wait this long before the paged KV pool releases unused capacity (default 45 seconds). Use 0 to disable idle contraction. Memory pressure can still release segments.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--kv-cold-max-idle-seconds".into()],
            dest: "kv_cold_max_idle_seconds".into(),
            kind: Kind::Store,
            convert: Some(to_float),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("SECONDS".into()),
            help: Some("Let idle contraction evict cached prefixes that no request used for this long, so an idle paged KV pool returns its memory to other processes (default 0: keep them until memory pressure). Needs idle contraction.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--kv-min-segments".into()],
            dest: "kv_min_segments".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Keep at least N paged KV segments in memory (0 selects the model default, usually 2).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--prefill-checkpoint-interval".into()],
            dest: "prefill_checkpoint_interval".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Save one mid-prefill checkpoint every N tokens on paged KV pools (0 disables it, default 0). Must be a multiple of 64 up to 1048576. Cannot be used with CRUCIBLE_EXACT=1.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--cache-idle-minutes".into()],
            dest: "cache_idle_minutes".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..10080".into()),
            help: Some("Allow eviction from the host cache after N idle minutes. The default is 0 (memory pressure or a full cache only).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--state-dir".into()],
            dest: "state_dir".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("DIR".into()),
            help: Some("Use a private directory for conversation state across restarts (absolute path, mode 0700). Paged models write 64-token .kvp pages and .gdp checkpoints in kv_pages_v1/<identity>/ on prefix reuse, eviction and bounded shutdown. The default daily write limit is 300 GiB. The legacy host cache writes a small state file and 4,096-token blocks. Example: ~/.cache/crucible/states".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--state-disk-max-temp-c".into()],
            dest: "state_disk_max_temp_c".into(),
            kind: Kind::Store,
            convert: Some(non_negative_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Pause new writes to --state-dir at N degrees Celsius. The default is 0 (off).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--state-disk-gib".into()],
            dest: "state_disk_gib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("1..65536".into()),
            help: Some("Largest size of the files in --state-dir (default 64 GiB).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--state-disk-write-gib-per-day".into()],
            dest: "state_disk_write_gib_per_day".into(),
            kind: Kind::Store,
            convert: Some(daily_write_limit),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..65536|unlimited".into()),
            help: Some("Limit SSD writes to --state-dir in GiB per local day across restarts (default 300). Use 0 for read-only access or unlimited to remove the daily limit.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--state-disk-write-delay-ms".into()],
            dest: "state_disk_write_delay_ms".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..60000".into()),
            help: Some("Tests only: each state write waits this long first (the same-second restore proof). Its states go to their own folder. Default 0.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--client-request-id-header".into()],
            dest: "client_request_id_header".into(),
            kind: Kind::Store,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("NAME".into()),
            help: Some("Name of the request header in which a gateway sends its id for the request. A valid value (1 to 64 characters of letters, digits and _ . : -) goes to the log lines as client_request_id; it is never part of a reply. It replaces CRUCIBLE_CLIENT_REQUEST_ID_HEADER. Default: X-Client-Request-Id.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--allowed-host".into()],
            dest: "allowed_host".into(),
            kind: Kind::Append,
            convert: None,
            choices: None,
            default: Arg::List(vec![]),
            default_is_str: false,
            metavar: Some("HOST[:PORT]".into()),
            help: Some("Strict mode: refuse (HTTP 403) every request whose Host header is not listed. Repeat the flag or use commas; HOST without a port matches any port; the match ignores case. It replaces CRUCIBLE_ALLOWED_HOSTS (same format). Default: any Host is accepted, which a reverse proxy needs; strict mode is the defence against DNS rebinding, so use it where a browser can reach the server, for example --allowed-host 127.0.0.1,localhost,[::1].".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--lenient-fields".into()],
            dest: "lenient_fields".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["on", "off"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("on: ignore an allow-list of request fields that cannot change the tokens (user, metadata, neutral sampling values, docs/OPENAI_CLIENTS.md); every other unknown field is still refused. off: strict mode, every unknown field is refused. Default on, or CRUCIBLE_LENIENT_FIELDS (0 turns it off).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--clamp-max-tokens".into(), "--no-clamp-max-tokens".into()],
            dest: "clamp_max_tokens".into(),
            kind: Kind::BoolOptional,
            convert: None,
            choices: None,
            default: Arg::Bool(true),
            default_is_str: false,
            metavar: None,
            help: Some("Lower max_tokens to the context room instead of rejecting the request (default on, as ./crucible start). --no-clamp-max-tokens refuses such a request with HTTP 400.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--yarn-reply-reserve".into()],
            dest: "yarn_reply_reserve".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("1..262144".into()),
            help: Some(format!(
                "YaRN servers only (--ctx above the model's native context or CRUCIBLE_ROPE_MODE=auto:F): a request is plain when its prompt plus min(max_tokens, N) - 1 fits native positions (262144 for {}; 1048576 for {}), else YaRN. The server lowers the max_tokens of a plain request to that limit; a reply that reaches it ends with finish_reason length, and the next request runs YaRN (default 32768).",
                super::family::format_family_list(|c| c.default_native_positions == 262_144),
                super::family::format_family_list(|c| c.default_native_positions == 1_048_576),
            )),
            required: false,
        },
        Action {
            option_strings: vec!["--temperature".into()],
            dest: "temperature".into(),
            kind: Kind::Store,
            convert: Some(to_float),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..2".into()),
            help: Some("Override the model temperature. Use 0 for greedy decoding. A scoring request defaults to 0.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--top-k".into()],
            dest: "top_k".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Override the model top_k up to its vocabulary size. Use 0 to disable the filter.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--top-p".into()],
            dest: "top_p".into(),
            kind: Kind::Store,
            convert: Some(to_float),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..1".into()),
            help: Some("Override the model top_p. Use 1 to disable the filter.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--min-p".into()],
            dest: "min_p".into(),
            kind: Kind::Store,
            convert: Some(to_float),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..1".into()),
            help: Some("Override the model min_p. Use 0 to disable the filter.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--presence-penalty".into()],
            dest: "presence_penalty".into(),
            kind: Kind::Store,
            convert: Some(to_float),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("-2..2".into()),
            help: Some("Override the model presence penalty. A scoring request keeps 0.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--frequency-penalty".into()],
            dest: "frequency_penalty".into(),
            kind: Kind::Store,
            convert: Some(to_float),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("-2..2".into()),
            help: Some("Override the model frequency penalty. A scoring request keeps 0.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--repetition-penalty".into()],
            dest: "repetition_penalty".into(),
            kind: Kind::Store,
            convert: Some(to_float),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0.01..2".into()),
            help: Some("Override the model repetition penalty. A scoring request keeps 1.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--output-sampling-preset".into()],
            dest: "output_sampling_preset".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(vec!["none".into(), "vendor-non-thinking".into()]),
            default: Arg::Str("none".into()),
            default_is_str: true,
            metavar: None,
            help: Some("Default output_sampling applied after </think> for thinking chat requests that send no output_sampling (default none: single-phase sampling; vendor-non-thinking: Qwen4 non-thinking values).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--default-max-tokens".into()],
            dest: "default_max_tokens".into(),
            kind: Kind::Store,
            convert: None,
            choices: None,
            default: Arg::Str("max".into()),
            default_is_str: true,
            metavar: Some("1..262144|max".into()),
            help: Some("Output tokens for a request that sends no max_tokens or max_completion_tokens (default max: all the context room after its prompt). A request count is not changed.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--max-body-mib".into()],
            dest: "max_body_mib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Largest request body: 1..64 MiB for text-only (default at least 16 MiB), or 1..1024 MiB with vision active (default 256 MiB).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--vision".into(), "--no-vision".into()],
            dest: "vision".into(),
            kind: Kind::BoolOptional,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Load the vision tower and accept image_url parts (base64 data: URLs). Enabled automatically when the checkpoint has a runnable vision tower and fits in UMA memory. Use --no-vision to disable image input and reclaim RAM.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--vision-max-pixels".into()],
            dest: "vision_max_pixels".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Downscale larger images to this pixel count (default 2560*1440, as Halogen).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--vision-max-images".into()],
            dest: "vision_max_images".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Most images in one request (default and limit 256).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--vision-max-image-mib".into()],
            dest: "vision_max_image_mib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Largest encoded image in MiB (default 16).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--thinking-answer-room".into()],
            dest: "thinking_answer_room".into(),
            kind: Kind::Store,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("auto|N".into()),
            help: Some("Reserve N tokens for the answer. The default is auto (the larger of 1024 tokens and 15%% of max_tokens; 0 under CRUCIBLE_EXACT=1). Use 0 to disable.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--min-thinking-tokens".into()],
            dest: "min_thinking_tokens".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::Int(256),
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("A thinking request with no explicit thinking budget is served with thinking off when the answer room leaves fewer than N tokens before the close (default 256; 0 = never). Below it the forced close sentence is a large part of the thinking.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--max-thinking-tokens".into()],
            dest: "max_thinking_tokens".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Server default thinking budget. A request's own budget wins.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--stream-tool-calls".into()],
            dest: "stream_tool_calls".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["on", "off"])),
            default: Arg::Str("on".into()),
            default_is_str: true,
            metavar: None,
            help: Some("Stream each tool call when it closes, or as it is written with a strict grammar (default on).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--end-of-turn-guard".into()],
            dest: "end_of_turn_guard".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["on", "off"])),
            default: Arg::Str("on".into()),
            default_is_str: true,
            metavar: None,
            help: Some("An end-of-turn token (<|im_end|> or <|endoftext|>) that the model writes inside its reasoning (16 a reply) or inside an open tool call (4 a reply) is kept as text and generation goes on, as in Halogen. A model that quotes a chat template then does not end its reply there. Chat requests only (default on; off: the token ends the reply, as before).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--thinking-loop-guard".into()],
            dest: "thinking_loop_guard".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["on", "off"])),
            default: Arg::Str("on".into()),
            default_is_str: true,
            metavar: None,
            help: Some("Guard against runaway loops inside thinking blocks only. Stage 1 suppresses repeated continuation logits while thinking stays open. Stage 2 closes thinking if a hard loop persists. Never intervenes outside thinking. Default on; forced off under CRUCIBLE_EXACT=1.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--tool-call-retry".into()],
            dest: "tool_call_retry".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("When a chat reply is only a malformed tool call, run its answer once more after the same reasoning, with a grammar that forces a tool call. The client gets the malformed text only when the retry fails too. A valid call costs nothing. The engine needs structured output. Off by default.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--max-requests-per-client".into()],
            dest: "max_requests_per_client".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: Some(strings(&["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47", "48", "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60", "61", "62", "63", "64"])),
            default: Arg::Int(0),
            default_is_str: false,
            metavar: Some("0..64".into()),
            help: Some("Open completion requests per client address (0, the default: no limit). All loopback clients share one address.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--log-engine-errors".into()],
            dest: "log_engine_errors".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Also log the raw text of engine errors that are not known engine messages. Off by default: such a text could quote request content, so use it only to debug with your own data.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--log-prefix-cache".into()],
            dest: "log_prefix_cache".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Log one stderr line per completed request with prefix-cache hit and miss counts. CRUCIBLE_LOG_PREFIX_CACHE=1 does the same. Off by default.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--content-special-tokens".into()],
            dest: "content_special_tokens".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["text", "parse"])),
            default: Arg::Str("text".into()),
            default_is_str: true,
            metavar: None,
            help: Some("Special-token strings such as <|im_end|> or <tool_call> in message content, tool results, tool arguments and tool definitions: text (default) encodes them as plain text; parse makes them control tokens, as before. Only the chat template writes control tokens with text. Prompts with no such string get the same IDs in both modes.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--lookup".into()],
            dest: "lookup".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: Some(strings(&["0", "1", "2", "3", "4", "5", "6", "7"])),
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..7".into()),
            help: Some("Prompt lookup depth for speculative requests. The default is 0 for NemoChonk and 7 for other models. Set 0 to disable lookup.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--mtp-window".into()],
            dest: "mtp_window".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..262144".into()),
            help: Some("MTP warm-up rows (mtp_prefix). On Qwen4 (default 0) and Flash-Next (default 4096), 0 sets an unbounded full-prompt MTP window; send \"spec\": 0 in the request JSON to disable MTP during serving. On GLM-5.3 (default 4096) and DeepSeek-V4.1, 0 disables MTP at startup. NemoChonk defaults to MTP-5 for single-slot greedy requests and MTP-3 otherwise. Set 0 to disable it. Set CRUCIBLE_EXACT=1 for byte-exact greedy runs.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-capture".into()],
            dest: "draft_capture".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("DIR".into()),
            help: Some("Batch mode, default off (#122): write draft vocabulary data of finished turns to DIR (absolute, made 0700). Never text, request IDs or times finer than the day.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-capture-mode".into()],
            dest: "draft_capture_mode".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["counts", "tokens"])),
            default: Arg::Str("counts".into()),
            default_is_str: true,
            metavar: None,
            help: Some("counts (default): block counts of generated tokens per day and turn class, numbers only; it never writes a token ID. tokens: a token ID spool for the machine-only training pipeline; only this exact value turns it on, and it needs the user's explicit approval.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-capture-max-gib".into()],
            dest: "draft_capture_max_gib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("1..1024".into()),
            help: Some("tokens mode: the spool size limit over all days (default 8).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-blocks".into()],
            dest: "draft_blocks".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("FILE".into()),
            help: Some("Batch mode: the draft head's 128-token vocabulary blocks (sorted unique IDs, comma-separated; default the built-in 64K head). It changes only the drafts, never an output (#122).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--dflash".into()],
            dest: "dflash".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("DIR".into()),
            help: Some(format!(
                "DFlash 2 draft directory for {}.",
                super::family::format_family_list(|c| c.supports_dflash),
            )),
            required: false,
        },
        Action {
            option_strings: vec!["--dflash-tree".into()],
            dest: "dflash_tree".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Verify draft tokens in a tree. Requires --dflash (Inkling 2 with --streams 1, Muse-Glimmer with --streams 1..8, or NemoChonk with --streams 1..8).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--lora".into()],
            dest: "lora".into(),
            kind: Kind::Store,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("DIR".into()),
            help: Some("Startup lm_head-only PEFT LoRA adapter directory (adapter_config.json and adapter_model.safetensors, or a peft/ subdirectory).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--ablate".into()],
            dest: "ablate".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("PATH".into()),
            help: Some("Opt-in runtime abliteration sidecar file (maps to CRUCIBLE_ABLATE). Serves both the stock model and <model>-ablit (alias <model>-abliterated) in one process by default (--ablate-mode request). Off by default; never downloads sidecars.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--ablate-mode".into()],
            dest: "ablate_mode".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["request", "all"])),
            default: Arg::None,
            default_is_str: false,
            metavar: Some("request|all".into()),
            help: Some("Abliteration mode with --ablate: request (default; serves both stock and <model>-ablit per request via CRUCIBLE_ABLATE_MODE=request) or all (process-wide abliteration for every request).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--trunk".into()],
            dest: "trunk".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("DIR".into()),
            help: Some("NemoChonk full-k54 trunk directory with trunk.safetensors and trunk.safetensors.index.json (sets CRUCIBLE_NEMO_TRUNK).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-overlay".into()],
            dest: "draft_overlay".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("PATH".into()),
            help: Some("Optional NemoChonk BF16 MTP draft overlay safetensors file (17 BF16 draft-layer tensors, plus optional FP32 router_biases). Disabled in exact mode.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-overlay-sha256".into()],
            dest: "draft_overlay_sha256".into(),
            kind: Kind::Store,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("HEX".into()),
            help: Some("Expected 64-hex SHA-256 digest for --draft-overlay (requires --draft-overlay).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-stats".into()],
            dest: "draft_stats".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Batch mode, default off (#122; needs --draft-capture in counts mode): also write counts of draft tokens by position, turn class and rejected target token to DIR/draft-stats-DAY.json. Counts of single token IDs only; the engine merges each request before it reports.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--default-thinking".into()],
            dest: "default_thinking".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["on", "off"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some(format!(
                "Thinking for chat requests that omit the switch and effort. Default on for {}. Default off for {}.",
                super::family::format_family_list(|c| c.default_thinking),
                super::family::format_family_list(|c| !c.default_thinking),
            )),
            required: false,
        },
        Action {
            option_strings: vec!["--systemd".into()],
            dest: "systemd".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Run as a systemd Type=notify service (the unit that ./crucible service install writes sets it): tell systemd when the engine is loaded and the port listens, feed the watchdog while the engine makes progress, and exit with code 3 when the engine stops. Needs NOTIFY_SOCKET.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--watchdog-stall-seconds".into()],
            dest: "watchdog_stall_seconds".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("10..600".into()),
            help: Some("With --systemd: stop feeding the systemd watchdog when the engine sent no line for this long (default 50). A hung engine is found within this time plus WatchdogSec.".into()),
            required: false,
        },
    ]
}

/// The namespace of parse_args, by attribute.
pub struct Args(pub Namespace);

impl Args {
    pub fn get(&self, dest: &str) -> &Arg {
        self.0.get(dest).unwrap_or(&Arg::None)
    }
    pub fn set(&mut self, dest: &str, value: Arg) {
        self.0.insert(dest.into(), value);
    }
    pub fn int(&self, dest: &str) -> Option<i64> {
        self.get(dest).int()
    }
    /// The idle delay, the age limit of cold pages (None: off) and the segment floor.
    pub(super) fn kv_pool_controls(&self) -> Result<(Option<f64>, Option<f64>, u64), &'static str> {
        let idle = self.get("kv_idle_shrink_seconds").float();
        if idle.is_some_and(|s| !s.is_finite() || s < 0.0) {
            return Err("--kv-idle-shrink-seconds must be finite and nonnegative (0 disables idle contraction)");
        }
        let cold = self.get("kv_cold_max_idle_seconds").float();
        if cold.is_some_and(|s| !s.is_finite() || s < 0.0) {
            return Err("--kv-cold-max-idle-seconds must be finite and nonnegative (0 keeps cached prefixes)");
        }
        let cold = cold.filter(|s| *s > 0.0);
        if cold.is_some() && idle == Some(0.0) {
            return Err("--kv-cold-max-idle-seconds needs idle contraction (--kv-idle-shrink-seconds above 0)");
        }
        let segments = self.int("kv_min_segments").unwrap_or(0);
        if !(0..=256).contains(&segments) {
            return Err("--kv-min-segments must be in [0,256] (0 selects the model default)");
        }
        // Canonicalize signed zero before serializing the validated interval for the engine.
        Ok((idle.map(f64::abs), cold, segments as u64))
    }
    /// Validated periodic prefill checkpoint interval (0 = disabled, or positive multiple of 64 up to 1048576).
    pub(super) fn prefill_checkpoint_interval(&self) -> Result<i64, &'static str> {
        let interval = self.int("prefill_checkpoint_interval").unwrap_or(0);
        if !(0..=1_048_576).contains(&interval) || interval % 64 != 0 {
            return Err("--prefill-checkpoint-interval must be 0 or a positive multiple of 64 (up to 1048576)");
        }
        Ok(interval)
    }
    pub fn flag(&self, dest: &str) -> bool {
        self.get(dest).flag()
    }
    pub fn opt_flag(&self, dest: &str) -> Option<bool> {
        match self.get(dest) {
            Arg::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn str(&self, dest: &str) -> Option<String> {
        self.get(dest).str().map(str::to_string)
    }
    /// args.host as the address object.
    pub fn host(&self) -> Ip {
        ip_address(self.get("host").str().unwrap_or("127.0.0.1")).expect("listen_address checked it")
    }
}

/// Requested vision mode from CLI flags: omitted (`Auto`), explicit `--vision` (`On`), or `--no-vision` (`Off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionMode {
    Auto,
    On,
    Off,
}

impl VisionMode {
    pub fn from_args(args: &Args) -> Self {
        match args.opt_flag("vision") {
            Some(true) => Self::On,
            Some(false) => Self::Off,
            None => Self::Auto,
        }
    }
}

/// True when explicit CLI flags require active vision (vision limits or >64 MiB request body).
pub fn vision_required_by_flags(args: &Args) -> bool {
    args.int("vision_max_pixels").is_some()
        || args.int("vision_max_images").is_some()
        || args.int("vision_max_image_mib").is_some()
        || args.int("max_body_mib").is_some_and(|b| b > 64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn regression_numeric_whitespace_matches_python() {
        // Python's numeric conversions accept Unicode spaces, but not ASCII record separators.
        for sep in '\x1c'..='\x1f' {
            assert!(to_int(&format!("{sep}5")).is_err());
            assert!(to_float(&format!("5{sep}")).is_err());
        }
        assert_eq!(to_int("\u{2003}5\t").ok(), Some(Arg::Int(5)));
        assert_eq!(to_float("\t5\u{2003}").ok(), Some(Arg::Float(5.0)));
    }

    proptest! {
        #[test]
        fn prop_signed_option_forms_agree(value in any::<i64>()) {
            let p = parser("crucible", "test", 80);
            let split = p.parse_args(&["--port".into(), value.to_string(), "model".into()]).unwrap();
            let joined = p.parse_args(&["model".into(), format!("--port={value}")]).unwrap();
            prop_assert_eq!(split["port"].int(), Some(value));
            prop_assert_eq!(split, joined);
        }

        #[test]
        fn prop_decimal_clamps_after_applying_sign(
            value in prop_oneof![any::<i128>(), any::<i64>().prop_map(i128::from)],
        ) {
            let digits = value.unsigned_abs().to_string();
            let sign = if value < 0 { '-' } else { '+' };
            let expected = value.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            prop_assert_eq!(to_int(&format!(" {sign}000_{digits} ")).ok(), Some(Arg::Int(expected)));
        }

        #[test]
        fn prop_float_digit_separators(a in any::<u16>(), b in any::<u16>(), exp in -30i8..30) {
            let plain = format!("-{a}{b}.5e{exp}");
            let grouped = format!("-{a}_{b}.5E{exp}");
            prop_assert_eq!(to_float(&grouped).ok(), Some(Arg::Float(plain.parse().unwrap())));
            let invalid = format!("-{a}_.{b}e{exp}");
            prop_assert!(to_float(&invalid).is_err());
        }

        #[test]
        fn prop_last_vision_flag_and_limits_are_independent(
            flags in prop::collection::vec(any::<bool>(), 0..7), body in 60..70i64, pixels in any::<bool>()
        ) {
            let mut args = vec!["model".to_owned(), format!("--max-body-mib={body}")];
            args.extend(flags.iter().map(|&on| if on { "--vision".into() } else { "--no-vision".into() }));
            if pixels {
                args.push("--vision-max-pixels=4096".into());
            }
            let parsed = Args(parser("crucible", "test", 80).parse_args(&args).unwrap());
            prop_assert_eq!(parsed.opt_flag("vision"), flags.last().copied());
            prop_assert_eq!(vision_required_by_flags(&parsed), pixels || body > 64);
        }
    }

    #[test]
    fn int_follows_python() {
        for (t, v) in [("12", 12), (" 7 ", 7), ("+5", 5), ("-5", -5), ("1_000", 1000), ("007", 7), ("0", 0)] {
            assert_eq!(to_int(t).ok(), Some(Arg::Int(v)), "{t}");
        }
        for t in ["", "1_", "_1", "1__0", "0x10", "1.0", "--1", "q"] {
            assert!(to_int(t).is_err(), "{t}");
        }
    }

    #[test]
    fn float_follows_python() {
        for (t, v) in [("0.5", 0.5), ("1", 1.0), ("-2", -2.0), (".5", 0.5), ("1e3", 1000.0), ("1_0.5", 10.5)] {
            assert_eq!(to_float(t).ok(), Some(Arg::Float(v)), "{t}");
        }
        assert!(matches!(to_float("nan"), Ok(Arg::Float(f)) if f.is_nan()));
        assert_eq!(to_float("-Infinity").ok(), Some(Arg::Float(f64::NEG_INFINITY)));
        for t in ["", "e5", ".", "1e", "x", "--1", "1_"] {
            assert!(to_float(t).is_err(), "{t}");
        }
    }

    #[test]
    fn state_dir_help_distinguishes_paged_and_legacy_files() {
        let help = parser("crucible-server", "test", 80).format_help();
        let text = help.split_whitespace().collect::<Vec<_>>().join(" ");
        for term in ["kv_pages_v1", "64-token", ".kvp", ".gdp", "4,096-token"] {
            assert!(text.contains(term), "Missing {term} in --state-dir help");
        }
    }

    #[test]
    fn paths_follow_pathlib() {
        for (t, v) in
            [("a//b/", "a/b"), ("", "."), ("./a/./b", "a/b"), ("//x", "//x"), ("///x", "/x"), ("/", "/"), ("..", "..")]
        {
            assert_eq!(normalize_path(t), v, "{t}");
        }
    }

    #[test]
    fn mtp_window_default_waits_for_the_checkpoint_family() {
        let p = parser("crucible-server", "0.44.0", 80);
        let parsed = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("parse"));
        assert_eq!(parsed.int("mtp_window"), None);
    }

    #[test]
    fn kv_cache_dtype_parses_fp16_q8_and_rejects_invalid() {
        let p = parser("crucible-server", "0.44.13", 80);
        let d0 = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("default"));
        assert_eq!(d0.str("kv_cache_dtype"), None);
        let d1 = Args(p.parse_args(&["/tmp/ckpt".into(), "--kv-cache-dtype".into(), "fp16".into()]).expect("fp16"));
        assert_eq!(d1.str("kv_cache_dtype").as_deref(), Some("fp16"));
        let d2 = Args(p.parse_args(&["/tmp/ckpt".into(), "--kv-cache-dtype".into(), "q8".into()]).expect("q8"));
        assert_eq!(d2.str("kv_cache_dtype").as_deref(), Some("q8"));
        let d3 = Args(p.parse_args(&["/tmp/ckpt".into(), "--kv-cache-dtype".into(), "q8-q4_1".into()]).expect("q8-q4_1"));
        assert_eq!(d3.str("kv_cache_dtype").as_deref(), Some("q8-q4_1"));
        assert!(p.parse_args(&["/tmp/ckpt".into(), "--kv-cache-dtype".into(), "fp8".into()]).is_err());
    }

    #[test]
    fn prompt_cache_ram_margin_gib_parses_integer_or_omitted() {
        let p = parser("crucible-server", "0.44.24", 80);
        let d0 = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("default"));
        assert_eq!(d0.int("prompt_cache_ram_margin_gib"), None);
        let d1 = Args(
            p.parse_args(&["/tmp/ckpt".into(), "--prompt-cache-ram-margin-gib".into(), "14".into()]).expect("14"),
        );
        assert_eq!(d1.int("prompt_cache_ram_margin_gib"), Some(14));
        assert!(
            p.parse_args(&["/tmp/ckpt".into(), "--prompt-cache-ram-margin-gib".into(), "notanint".into()]).is_err()
        );
    }

    #[test]
    fn moe_top_k_and_alpha_norm_parse_cleanly() {
        let p = parser("crucible-server", "0.44.24", 80);
        let d0 = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("default"));
        assert_eq!(d0.int("moe_top_k"), None);
        assert!(!d0.flag("moe_alpha_norm"));
        let d1 = Args(
            p.parse_args(&["/tmp/ckpt".into(), "--moe-top-k".into(), "16".into(), "--moe-alpha-norm".into()])
                .expect("override"),
        );
        assert_eq!(d1.int("moe_top_k"), Some(16));
        assert!(d1.flag("moe_alpha_norm"));
        assert!(p.parse_args(&["/tmp/ckpt".into(), "--moe-top-k".into(), "abc".into()]).is_err());
    }

    #[test]
    fn vision_bool_optional_parses_auto_on_off_and_last_wins() {
        let p = parser("crucible-server", "0.50.0", 80);
        let auto = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("auto"));
        assert_eq!(auto.opt_flag("vision"), None);
        assert_eq!(VisionMode::from_args(&auto), VisionMode::Auto);

        let on = Args(p.parse_args(&["/tmp/ckpt".into(), "--vision".into()]).expect("on"));
        assert_eq!(on.opt_flag("vision"), Some(true));
        assert_eq!(VisionMode::from_args(&on), VisionMode::On);

        let off = Args(p.parse_args(&["/tmp/ckpt".into(), "--no-vision".into()]).expect("off"));
        assert_eq!(off.opt_flag("vision"), Some(false));
        assert_eq!(VisionMode::from_args(&off), VisionMode::Off);

        let on_then_off =
            Args(p.parse_args(&["/tmp/ckpt".into(), "--vision".into(), "--no-vision".into()]).expect("last off"));
        assert_eq!(VisionMode::from_args(&on_then_off), VisionMode::Off);

        let off_then_on =
            Args(p.parse_args(&["/tmp/ckpt".into(), "--no-vision".into(), "--vision".into()]).expect("last on"));
        assert_eq!(VisionMode::from_args(&off_then_on), VisionMode::On);

        assert!(!vision_required_by_flags(&auto));
        let px = Args(p.parse_args(&["/tmp/ckpt".into(), "--vision-max-pixels".into(), "1000000".into()]).unwrap());
        assert!(vision_required_by_flags(&px));
        let imgs = Args(p.parse_args(&["/tmp/ckpt".into(), "--vision-max-images".into(), "4".into()]).unwrap());
        assert!(vision_required_by_flags(&imgs));
        let imib = Args(p.parse_args(&["/tmp/ckpt".into(), "--vision-max-image-mib".into(), "8".into()]).unwrap());
        assert!(vision_required_by_flags(&imib));
        let body64 = Args(p.parse_args(&["/tmp/ckpt".into(), "--max-body-mib".into(), "64".into()]).unwrap());
        assert!(!vision_required_by_flags(&body64));
        let body65 = Args(p.parse_args(&["/tmp/ckpt".into(), "--max-body-mib".into(), "65".into()]).unwrap());
        assert!(vision_required_by_flags(&body65));
    }

    #[test]
    fn memory_reserve_gib_parses_integer_or_omitted() {
        let p = parser("crucible-server", "0.50.0", 80);
        let d0 = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("default"));
        assert_eq!(d0.int("memory_reserve_gib"), None);
        let d1 = Args(p.parse_args(&["/tmp/ckpt".into(), "--memory-reserve-gib".into(), "12".into()]).expect("12"));
        assert_eq!(d1.int("memory_reserve_gib"), Some(12));
        assert!(p.parse_args(&["/tmp/ckpt".into(), "--memory-reserve-gib".into(), "nope".into()]).is_err());
    }

    #[test]
    fn log_prefix_cache_flag_defaults_off_and_parses() {
        let p = parser("crucible-server", "0.50.0", 80);
        let d0 = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("default"));
        assert!(!d0.flag("log_prefix_cache"));
        let d1 = Args(p.parse_args(&["/tmp/ckpt".into(), "--log-prefix-cache".into()]).expect("enabled"));
        assert!(d1.flag("log_prefix_cache"));
    }
}
