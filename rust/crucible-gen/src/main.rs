//! crucible-gen: greedy generation through the engine C ABI, linked with the real libcrucible_engine.a.
//! The Pillar 2 M0 smoke program: its token IDs must equal `crucible-qwen4 gen --spec 0`.
//!
//!   crucible-gen CKPT (--ids a,b,c | --prompts FILE) [--n 64] [--ctx 4096] [--spec 0] [--prefill auto|0|R] [--batch]
//!                [--fail-load-first BAD_CKPT] [--mem]
//!
//! --fail-load-first BAD_CKPT: load BAD_CKPT first in the same process; that load must fail with a status (exit 3 if it
//! loads). Then CKPT loads and runs as usual (Pillar 2 M1: a load after a failed load). --mem: print the device memory
//! ("mem: PHASE free=BYTES total=BYTES", hipMemGetInfo) after the failed load and after the engine is freed. The first
//! reading comes after a load call, so the HIP runtime starts after the load has set its environment defaults.
//!
//! --prompts FILE: one prompt per line (comma- or space-separated IDs). Each prompt prints one line `ids: ...`, in
//! order, as gen prints it. Without --batch the prompts run one after another on one slot; with --batch they run
//! together on one slot each, in one plain decode step per token.
mod checkpoint_policy;

use crucible_ffi::{Engine, Event, LoadConfig, OpenRequest, PrefillRows, Session, SessionConfig};
use std::collections::BTreeMap;
use std::process::ExitCode;
use std::time::Instant;

struct Args {
    checkpoint: String,
    prompts: Vec<Vec<i32>>,
    n: i32,
    ctx: i32,
    spec: i32,
    prefill: PrefillRows,
    batch: bool,
    fail_load_first: Option<String>,
    mem: bool,
    moe_top_k: Option<i32>,
    moe_alpha_norm: bool,
}

unsafe extern "C" {
    // libamdhip64, which the real engine archive links.
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
}

/// One "mem:" line with the free and total device memory of the current device.
fn print_memory(phase: &str) {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: both pointers are valid for writes; hipMemGetInfo writes two size_t values.
    let status = unsafe { hipMemGetInfo(&mut free, &mut total) };
    if status == 0 {
        println!("mem: {phase} free={free} total={total}");
    } else {
        println!("mem: {phase} hipMemGetInfo failed ({status})");
    }
}

fn parse_ids(text: &str) -> Result<Vec<i32>, String> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<i32>().map_err(|_| format!("bad token ID: {t}")))
        .collect()
}

fn parse_args() -> Result<Args, String> {
    let mut argv = std::env::args().skip(1);
    let checkpoint = argv.next().ok_or("missing CKPT")?;
    let mut args = Args {
        checkpoint,
        prompts: Vec::new(),
        n: 64,
        ctx: 4096,
        spec: 0,
        prefill: PrefillRows::Auto,
        batch: false,
        fail_load_first: None,
        mem: false,
        moe_top_k: None,
        moe_alpha_norm: false,
    };
    while let Some(flag) = argv.next() {
        if flag == "--batch" {
            args.batch = true;
            continue;
        }
        if flag == "--mem" {
            args.mem = true;
            continue;
        }
        if flag == "--moe-alpha-norm" {
            args.moe_alpha_norm = true;
            continue;
        }
        let value = argv.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let number = || value.parse::<i32>().map_err(|_| format!("{flag}: bad number {value}"));
        match flag.as_str() {
            "--ids" => args.prompts.push(parse_ids(&value)?),
            "--prompts" => {
                let text = std::fs::read_to_string(&value).map_err(|e| format!("cannot read {value}: {e}"))?;
                for line in text.lines().filter(|l| !l.trim().is_empty()) {
                    args.prompts.push(parse_ids(line)?);
                }
            }
            "--fail-load-first" => args.fail_load_first = Some(value.clone()),
            "--n" => args.n = number()?,
            "--ctx" => args.ctx = number()?,
            "--spec" => args.spec = number()?,
            "--moe-top-k" => {
                let k = number()?;
                if !(1..=32).contains(&k) {
                    return Err("--moe-top-k must be in 1..=32".into());
                }
                args.moe_top_k = Some(k);
            }
            "--prefill" => {
                args.prefill = match value.as_str() {
                    "auto" => PrefillRows::Auto,
                    "0" => PrefillRows::Small,
                    _ => PrefillRows::Rows(number()?),
                }
            }
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if args.prompts.is_empty() || args.prompts.iter().any(|p| p.is_empty()) {
        return Err("give at least one nonempty prompt (--ids or --prompts)".into());
    }
    if args.batch && args.prompts.len() > 8 {
        return Err("--batch takes at most 8 prompts".into());
    }
    checkpoint_policy::validate_moe_flags(&args.checkpoint, args.moe_top_k, args.moe_alpha_norm)?;
    Ok(args)
}

/// Adds the events of one call: tokens to their request, and drops finished requests from `live`.
fn absorb(events: Vec<Event>, tokens: &mut BTreeMap<u64, Vec<i32>>, live: &mut Vec<u64>) -> Result<(), String> {
    for event in events {
        match event {
            Event::Token { request_id, token, .. } => tokens.entry(request_id).or_default().push(token),
            Event::Done { request_id, .. } => live.retain(|id| *id != request_id),
            Event::Error { request_id, message, .. } => return Err(format!("request {request_id}: {message}")),
            Event::Opened { .. } | Event::PartEnd => {}
        }
    }
    Ok(())
}

/// Runs the requests: open all, prefill each until its first token, then decode until each is done. With one
/// request this is the serve sequence of one turn; with several it is one batched step per token.
fn run(session: &mut Session<'_>, requests: &[(u64, OpenRequest)]) -> Result<BTreeMap<u64, Vec<i32>>, String> {
    let mut tokens: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
    let mut live: Vec<u64> = Vec::new();
    let err = |e: crucible_ffi::Error| e.to_string();
    for (id, request) in requests {
        live.push(*id);
        absorb(session.open(*id, request).map_err(err)?, &mut tokens, &mut live)?;
    }
    for (id, _) in requests {
        while live.contains(id) && !tokens.contains_key(id) {
            absorb(session.prefill(*id).map_err(err)?, &mut tokens, &mut live)?;
            session.settle().map_err(err)?;
        }
    }
    let speculative = requests.iter().any(|(_, r)| r.spec > 0);
    while !live.is_empty() {
        let ids = live.clone();
        let events = if speculative { session.verify_step(&ids) } else { session.step(&ids) }.map_err(err)?;
        absorb(events, &mut tokens, &mut live)?;
        session.settle().map_err(err)?;
    }
    Ok(tokens)
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("crucible-gen: {message}");
            eprintln!(
                "usage: crucible-gen CKPT (--ids a,b,c | --prompts FILE) [--n 64] [--ctx 4096] [--spec 0] \
                 [--prefill auto|0|R] [--batch] [--fail-load-first BAD_CKPT] [--mem] \
                 [--moe-top-k N] [--moe-alpha-norm]"
            );
            return ExitCode::from(2);
        }
    };
    if let Some(k) = args.moe_top_k {
        std::env::set_var("CRUCIBLE_MOE_TOP_K", k.to_string());
    }
    if args.moe_alpha_norm {
        std::env::set_var("CRUCIBLE_MOE_ALPHA_NORM", "1");
    }
    let mut config = LoadConfig::new(args.checkpoint.clone(), args.ctx);
    config.prefill_rows = args.prefill;
    if let Some(bad) = &args.fail_load_first {
        let mut bad_config = LoadConfig::new(bad.clone(), args.ctx);
        bad_config.prefill_rows = args.prefill;
        match Engine::load(&bad_config) {
            Ok(_) => {
                eprintln!("crucible-gen: the load of {bad} must fail, and it loaded");
                return ExitCode::from(3);
            }
            Err(error) => println!("failed load: {error}"),
        }
        if args.mem {
            print_memory("after-failed-load");
        }
    }
    let started = Instant::now();
    let engine = match Engine::load(&config) {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("crucible-gen: {error}");
            return ExitCode::from(1);
        }
    };
    let slots = if args.batch { args.prompts.len() as i32 } else { 1 };
    let mut session = match engine.session(&SessionConfig::new(slots)) {
        Ok(session) => session,
        Err(error) => {
            eprintln!("crucible-gen: {error}");
            return ExitCode::from(1);
        }
    };
    eprintln!("crucible-gen: engine and {slots} slot(s) ready in {:.1} s", started.elapsed().as_secs_f64());
    let requests: Vec<(u64, OpenRequest)> = args
        .prompts
        .iter()
        .enumerate()
        .map(|(i, ids)| (i as u64 + 1, OpenRequest { spec: args.spec, ..OpenRequest::greedy(ids.clone(), args.n) }))
        .collect();
    let mut outputs: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
    let groups: Vec<&[(u64, OpenRequest)]> =
        if args.batch { vec![&requests[..]] } else { requests.chunks(1).collect() };
    for group in groups {
        match run(&mut session, group) {
            Ok(tokens) => outputs.extend(tokens),
            Err(message) => {
                eprintln!("crucible-gen: {message}");
                return ExitCode::from(1);
            }
        }
    }
    for (id, _) in &requests {
        let line: Vec<String> = outputs.get(id).map(|t| t.iter().map(|x| x.to_string()).collect()).unwrap_or_default();
        println!("ids: {}", line.join(" "));
    }
    if args.mem {
        drop(session);
        drop(engine);
        print_memory("after-free");
    }
    ExitCode::SUCCESS
}
