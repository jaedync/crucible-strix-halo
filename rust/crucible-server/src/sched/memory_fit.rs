//! server/memory_fit.py: memory stage 2, the server side of the engine's start-time memory fit
//! (engine/runtime/batch_admission.h FitServeLayout, engine/serve/batched_serve.h BatchFitJson), and the holder scan
//! of tools/crucible_cli/memfit.py memory_holders (with processes.py own_processes and process_name).
use crucible_chat::{Dict, Value};
use std::path::Path;

/// server/memory_fit.py: STEPS
pub const STEPS: [&str; 3] = ["cache", "streams", "context"];
/// server/memory_fit.py: FIT_KEYS
pub const FIT_KEYS: [&str; 5] = ["step", "requested", "cache_mib", "free_bytes", "need_bytes"];
/// server/memory_fit.py: HOLDERS_SHOWN
pub const HOLDERS_SHOWN: usize = 3;

/// server/memory_fit.py: MemoryFit
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryFit {
    pub step: String,
    pub requested_streams: i64,
    pub requested_context: i64,
    pub requested_cache_mib: i64,
    pub streams: i64,
    pub context: i64,
    pub cache_mib: i64,
    pub free_bytes: i64,
    pub need_bytes: i64,
}

/// tools/crucible_cli/memfit.py: MemoryHolder
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryHolder {
    pub pid: i64,
    pub name: String,
    pub rss: i64,
    pub gtt: i64,
}

/// server/memory_fit.py: _count
fn count(value: Option<&Value>, low: i64, high: i64) -> Option<i64> {
    match value {
        Some(Value::Int(v)) if (low..=high).contains(v) => Some(*v),
        _ => None,
    }
}

/// server/memory_fit.py: parse_fit. The engine's fit object for a ready event that names streams slots at
/// context, or None when it does not match the request (requested: (streams, context, cache_mib)).
pub fn parse_fit(
    fit: &Value,
    streams: Option<&Value>,
    context: Option<&Value>,
    requested: (i64, i64, i64),
    short_streams: i64,
) -> Option<MemoryFit> {
    let (want_streams, want_context, want_cache) = requested;
    let Value::Dict(fit) = fit else { return None };
    if fit.len() != FIT_KEYS.len() || !FIT_KEYS.iter().all(|k| fit.contains_key(*k)) {
        return None;
    }
    let step = fit["step"].as_str().filter(|s| STEPS.contains(s))?;
    let want =
        Value::Dict(crate::dict! {"streams" => want_streams, "context" => want_context, "cache_mib" => want_cache});
    if !crucible_chat::value::py_eq(&fit["requested"], &want) {
        return None;
    }
    let streams = count(streams, short_streams + 1, want_streams)?;
    let context = count(context, 1, want_context)?;
    let cache = count(fit.get("cache_mib"), 0, want_cache)?;
    let free = count(fit.get("free_bytes"), 0, 1 << 60)?;
    let need = count(fit.get("need_bytes"), 0, 1 << 60)?;
    let ok = match step {
        "cache" => streams == want_streams && context == want_context && cache < want_cache,
        "streams" => streams < want_streams && context == want_context,
        _ => streams == short_streams + 1 && context < want_context,
    };
    ok.then(|| MemoryFit {
        step: step.into(),
        requested_streams: want_streams,
        requested_context: want_context,
        requested_cache_mib: want_cache,
        streams,
        context,
        cache_mib: cache,
        free_bytes: free,
        need_bytes: need,
    })
}

/// f"{n:,}"
pub fn thousands(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 {
        format!("-{out}")
    } else {
        out
    }
}

/// server/memory_fit.py: _layout
fn layout(streams: i64, context: i64, cache_mib: i64) -> String {
    let text =
        format!("{streams} {} of {} tokens", if streams == 1 { "session" } else { "sessions" }, thousands(context));
    if cache_mib != 0 {
        format!("{text} with a {} MiB conversation cache", thousands(cache_mib))
    } else {
        text
    }
}

/// server/memory_fit.py: _gib
fn gib(value: i64) -> String {
    format!("{:.1} GiB", value as f64 / (1u64 << 30) as f64)
}

/// server/memory_fit.py: fit_line. One line: the requested layout and why it does not fit, the started layout,
/// the holders (None: the scan is not available) and the choices.
pub fn fit_line(fit: &MemoryFit, holders: Option<&[MemoryHolder]>) -> String {
    let names = match holders {
        None => "not known (the holder scan of tools/crucible_cli is not available)".to_string(),
        Some(holders) => holders
            .iter()
            .map(|h| {
                format!("PID {} {}: {:.1} GB host, {:.1} GB GPU", h.pid, h.name, h.rss as f64 / 1e9, h.gtt as f64 / 1e9)
            })
            .collect::<Vec<_>>()
            .join("; "),
    };
    let names = if names.is_empty() { "no readable process memory values".to_string() } else { names };
    let verb = if fit.requested_streams == 1 { "needs" } else { "need" };
    format!(
        "Memory fit: {} {verb} {} free (with the start-time reserve), but only {} is free. Crucible starts {}. \
         Programs that hold the most memory: {names}. Crucible does not stop other programs. For the requested \
         layout, free memory and start again, or use the smaller 3.05 pack. Use --fit off to refuse a layout that \
         does not fit.",
        layout(fit.requested_streams, fit.requested_context, fit.requested_cache_mib),
        gib(fit.need_bytes),
        gib(fit.free_bytes),
        layout(fit.streams, fit.context, fit.cache_mib),
    )
}

/// server/memory_fit.py: sessions_line. "Sessions: 3 of 262,144 tokens (memory fit; 4 requested)."; None without
/// the counts.
pub fn sessions_line(sessions: Option<i64>, context: Option<i64>, fit: Option<&MemoryFit>) -> Option<String> {
    let (sessions, context) = (sessions?, context?);
    let mut text = format!("Sessions: {sessions} of {} tokens", thousands(context));
    if let Some(fit) = fit {
        text += &format!(" (memory fit; {} requested)", fit.requested_streams);
    }
    Some(text + ".")
}

/// tools/crucible_cli/memfit.py: _fields
fn fields(path: &Path) -> Dict {
    let Ok(text) = std::fs::read_to_string(path) else { return Dict::new() };
    text.lines().filter_map(|line| line.split_once(':').map(|(k, v)| (k.to_string(), Value::str(v)))).collect()
}

/// tools/crucible_cli/memfit.py: _size
fn size(text: Option<&Value>) -> i64 {
    let text = text.and_then(Value::as_str).unwrap_or("");
    let parts: Vec<&str> = text.split_whitespace().collect();
    let factor = match parts.as_slice() {
        [_, "B" | "bytes"] => 1,
        [_, "kB" | "KiB"] => 1024,
        [_, "MiB"] => 1 << 20,
        [_, "GiB"] => 1 << 30,
        _ => return 0,
    };
    parts[0].parse::<i64>().map_or(0, |n| n.max(0).saturating_mul(factor))
}

/// tools/crucible_cli/processes.py: process_name
fn process_name(entry: &Path) -> String {
    let name =
        std::fs::read_to_string(entry.join("comm")).map(|t| t.trim().to_string()).unwrap_or_else(|_| "unknown".into());
    let name: String = name.chars().filter(|c| !c.is_control()).take(80).collect();
    if name.is_empty() {
        "unknown".into()
    } else {
        name
    }
}

/// tools/crucible_cli/memfit.py: memory_holders over own_processes (the user's processes under proc).
pub fn memory_holders(proc: &Path, uid: u32, limit: usize) -> Vec<MemoryHolder> {
    use std::os::unix::fs::MetadataExt;
    let mut holders = vec![];
    let Ok(entries) = std::fs::read_dir(proc) else { return holders };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let path = entry.path();
        if !std::fs::metadata(&path).is_ok_and(|m| m.uid() == uid) {
            continue;
        }
        let rss = size(fields(&path.join("status")).get("VmRSS"));
        let mut clients: indexmap::IndexMap<(String, String), i64> = indexmap::IndexMap::new();
        if let Ok(fds) = std::fs::read_dir(path.join("fdinfo")) {
            for fd in fds.flatten() {
                let f = fields(&fd.path());
                let get = |k: &str, d: &str| f.get(k).and_then(Value::as_str).unwrap_or(d).trim().to_string();
                let key = (get("drm-pdev", ""), get("drm-client-id", "unknown"));
                let bytes = size(f.get("drm-memory-gtt")).max(size(f.get("drm-total-gtt")));
                let slot = clients.entry(key).or_insert(0);
                *slot = (*slot).max(bytes);
            }
        }
        let gtt: i64 = clients.values().sum();
        if rss != 0 || gtt != 0 {
            holders.push(MemoryHolder { pid: name.parse().unwrap_or(0), name: process_name(&path), rss, gtt });
        }
    }
    holders.sort_by_key(|h| (-(h.rss.max(h.gtt)), h.pid));
    holders.truncate(limit);
    holders
}

/// server/memory_fit.py: memory_holders_now. The user's processes that hold the most memory, without the server
/// and its engine (exclude: PIDs).
pub fn memory_holders_now(exclude: &[i64], proc: &Path, uid: u32) -> Vec<MemoryHolder> {
    memory_holders(proc, uid, HOLDERS_SHOWN + exclude.len())
        .into_iter()
        .filter(|h| !exclude.contains(&h.pid))
        .take(HOLDERS_SHOWN)
        .collect()
}

#[cfg(test)]
mod tests {
    //! server/tests/test_memory_fit.py (the unit parts; the fake-engine parts are in batch_fake_tests.rs).
    use super::*;
    const GIB: i64 = 1 << 30;

    fn holder(pid: i64, name: &str, rss_gb: f64, gtt_gb: f64) -> MemoryHolder {
        MemoryHolder { pid, name: name.into(), rss: (rss_gb * 1e9) as i64, gtt: (gtt_gb * 1e9) as i64 }
    }

    fn fit(step: &str, (rs, rc, rm): (i64, i64, i64), (s, c, m): (i64, i64, i64), free: i64, need: i64) -> MemoryFit {
        MemoryFit {
            step: step.into(),
            requested_streams: rs,
            requested_context: rc,
            requested_cache_mib: rm,
            streams: s,
            context: c,
            cache_mib: m,
            free_bytes: free,
            need_bytes: need,
        }
    }

    #[test]
    fn test_the_fit_line_names_old_and_new_values_the_cause_and_the_holders() {
        let f = fit("streams", (4, 262144, 9700), (3, 262144, 2048), 70 * GIB, 80 * GIB);
        let line = fit_line(&f, Some(&[holder(4120, "ollama", 0.4, 31.2), holder(2210, "firefox", 6.1, 0.0)]));
        assert!(!line.contains('\n'));
        assert!(line.starts_with("Memory fit: "));
        assert!(line.contains("4 sessions of 262,144 tokens with a 9,700 MiB conversation cache need 80.0 GiB free"));
        assert!(line.contains("70.0 GiB is free"));
        assert!(line.contains("Crucible starts 3 sessions of 262,144 tokens with a 2,048 MiB conversation cache"));
        assert!(line.contains("PID 4120 ollama: 0.4 GB host, 31.2 GB GPU; PID 2210 firefox: 6.1 GB host, 0.0 GB GPU"));
        assert!(line.contains("Crucible does not stop other programs"));
        assert!(line.contains("3.05 pack") && line.contains("--fit off"));
        let one = fit_line(&fit("context", (1, 262144, 0), (1, 131072, 0), 8 * GIB, 16 * GIB), Some(&[]));
        assert!(
            one.contains("1 session of 262,144 tokens needs")
                && one.contains("Crucible starts 1 session of 131,072 tokens.")
        );
        assert!(one.contains("no readable process memory values"));
    }

    #[test]
    fn test_the_fit_line_says_when_the_holder_scan_is_not_available() {
        let line = fit_line(&fit("streams", (4, 262144, 9700), (3, 262144, 2048), 70 * GIB, 80 * GIB), None);
        assert!(line.contains(
            "Programs that hold the most memory: not known (the holder scan of tools/crucible_cli is not available)"
        ));
    }

    #[test]
    fn test_the_holder_scan_leaves_out_the_server_and_its_engine() {
        let root = std::env::temp_dir().join(format!("m2sched-proc-{}", std::process::id()));
        for (pid, name, gtt) in [(10, "crucible", 70_000_000i64), (11, "python", 0), (12, "ollama", 31_000_000)] {
            let entry = root.join(pid.to_string());
            std::fs::create_dir_all(entry.join("fdinfo")).expect("fixture");
            std::fs::write(entry.join("comm"), format!("{name}\n")).expect("fixture");
            std::fs::write(entry.join("status"), "VmRSS:\t1000 kB\n").expect("fixture");
            std::fs::write(
                entry.join("fdinfo").join("5"),
                format!("drm-client-id:\t{pid}\ndrm-memory-gtt:\t{gtt} KiB\n"),
            )
            .expect("fixture");
        }
        // SAFETY: getuid has no preconditions.
        let uid = unsafe { libc::getuid() };
        let found = memory_holders_now(&[10, 11], &root, uid);
        std::fs::remove_dir_all(&root).expect("cleanup");
        assert_eq!(
            found.iter().map(|h| (h.pid, h.name.clone(), h.gtt)).collect::<Vec<_>>(),
            vec![(12, "ollama".to_string(), 31_000_000 * 1024)]
        );
    }

    #[test]
    fn test_sessions_line() {
        let f = fit("streams", (4, 262144, 9700), (3, 262144, 2048), 70 * GIB, 80 * GIB);
        assert_eq!(
            sessions_line(Some(3), Some(262144), Some(&f)).as_deref(),
            Some("Sessions: 3 of 262,144 tokens (memory fit; 4 requested).")
        );
        assert_eq!(sessions_line(Some(2), Some(128), None).as_deref(), Some("Sessions: 2 of 128 tokens."));
        assert_eq!(sessions_line(None, Some(128), None), None);
    }

    fn fit_value(step: &str, requested: (i64, i64, i64), cache: i64) -> Value {
        Value::Dict(crate::dict! {"step" => step, "requested" => Value::Dict(crate::dict! {"streams" => requested.0,
        "context" => requested.1, "cache_mib" => requested.2}), "cache_mib" => cache,
        "free_bytes" => 70 * GIB, "need_bytes" => 80 * GIB})
    }

    #[test]
    fn test_a_fit_that_does_not_match_the_request_is_rejected() {
        // The parse_fit part of test_a_fit_that_does_not_match_the_request_is_a_protocol_error (each fixture case).
        let req = (2, 128, 0);
        let n = |v: i64| Some(Value::Int(v));
        let p = |f: &Value, s: i64, c: i64| parse_fit(f, n(s).as_ref(), n(c).as_ref(), req, 0);
        assert!(p(&fit_value("streams", (3, 128, 0), 0), 1, 128).is_none());
        assert!(p(&fit_value("streams", req, 0), 3, 128).is_none());
        assert!(p(&fit_value("shrink", req, 0), 1, 128).is_none());
        assert!(p(&fit_value("cache", req, 0), 1, 128).is_none());
        assert!(p(&fit_value("streams", req, 0), 2, 64).is_none());
        assert!(p(&fit_value("context", req, 0), 2, 128).is_none());
        assert!(p(&fit_value("cache", req, 1), 2, 128).is_none());
        let ok = p(&fit_value("streams", req, 0), 1, 128).expect("a fewer-slot fit");
        assert_eq!((ok.step.as_str(), ok.requested_streams, ok.streams, ok.context), ("streams", 2, 1, 128));
        let cache =
            parse_fit(&fit_value("cache", (2, 128, 9700), 2048), n(2).as_ref(), n(128).as_ref(), (2, 128, 9700), 0)
                .expect("cache fit");
        assert_eq!((cache.requested_cache_mib, cache.cache_mib), (9700, 2048));
        assert!(
            parse_fit(&fit_value("context", (1, 128, 0), 0), n(1).as_ref(), n(64).as_ref(), (1, 128, 0), 0).is_some()
        );
    }
}
