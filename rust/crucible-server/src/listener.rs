//! ThreadingHTTPServer with the Handler of server/http.py: one thread per connection, the connection slots
//! (MAX_CONNECTIONS), the read deadlines (RA-7) and the pool of connections without the key (Unkeyed).
use crate::conn::{read_head, HeadRead, TcpConn};
use crate::handler::{Handler, Incoming};
use crate::pyval::monotonic;
use crate::service::Service;
use crate::tunables;
use crate::wire::Wire;
use std::collections::HashMap;
use std::io::Write;
use std::net::{IpAddr, Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const BUSY_BODY: &str =
    r#"{"error":{"message":"Too many connections. Try again later.","type":"server_error","param":null,"code":null}}"#;
const LARGE_BODY_TRIM_BYTES: u64 = 64 * 1024;
const TRIM_COOLDOWN_MS: u64 = 2000;
static LAST_TRIM_MS: AtomicU64 = AtomicU64::new(0);

/// glibc ignores an empty `MALLOC_ARENA_MAX`.
fn has_arena_env_override(arena_max: Option<&str>, glibc_tunables: Option<&str>) -> bool {
    arena_max.is_some_and(|v| !v.is_empty()) || glibc_tunables.is_some_and(|v| v.contains("arena_max"))
}

fn should_trim_request(
    is_post: bool,
    declared_len: Option<u64>,
    had_head_error: bool,
    response_started: bool,
    body_read: bool,
) -> bool {
    declared_len.is_some_and(|n| n >= LARGE_BODY_TRIM_BYTES)
        || had_head_error
        || (is_post && (!response_started || (body_read && declared_len.is_none())))
}

/// The malloc arenas that all threads of the server share.
///
/// The tokenizer encodes the pieces of a prompt on one rayon worker per core, and each piece makes many small
/// allocations. With 2 arenas, 32 workers wait for each other in malloc: a chat of 318K tokens took 448 ms to encode,
/// against 110 ms with 8 arenas, 64 ms with 16 and 44 ms with 34. After six rounds of 16 long chats at the same time
/// and a trim, the server kept 428, 469, 528 and 610 MiB.
pub const SERVER_ARENAS: usize = 8;

/// Cap glibc per-thread malloc arenas for the HTTP server before worker threads start.
///
/// `Server::serve` spawns a thread per connection; glibc's default arena cap (`8 * nproc`)
/// lets transient large request parses spread across dozens of arenas and retain dirty
/// anonymous pages indefinitely. Honors explicit `MALLOC_ARENA_MAX` or `GLIBC_TUNABLES` overrides.
pub fn configure_server_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let arena_max = std::env::var_os("MALLOC_ARENA_MAX");
        let tunables = std::env::var_os("GLIBC_TUNABLES");
        let arena_s = arena_max.as_ref().map(|v| v.to_string_lossy());
        let tunables_s = tunables.as_ref().map(|v| v.to_string_lossy());
        if !has_arena_env_override(arena_s.as_deref(), tunables_s.as_deref()) {
            // SAFETY: `mallopt(M_ARENA_MAX, n)` is a documented glibc allocator tuning call.
            unsafe {
                libc::mallopt(libc::M_ARENA_MAX, SERVER_ARENAS as libc::c_int);
            }
        }
    }
}

/// Return freed glibc heap pages to the OS at most once per `TRIM_COOLDOWN_MS` (unless `force` is true).
pub fn maybe_trim_heap(force: bool) -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let now_ms = ((monotonic().max(0.0) * 1000.0) as u64).max(1);
        if force {
            LAST_TRIM_MS.store(now_ms, Ordering::Relaxed);
        } else {
            let mut prev = LAST_TRIM_MS.load(Ordering::Relaxed);
            loop {
                if prev != 0 && now_ms.saturating_sub(prev) < TRIM_COOLDOWN_MS {
                    return false;
                }
                match LAST_TRIM_MS.compare_exchange_weak(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => break,
                    Err(actual) => prev = actual,
                }
            }
        }
        // SAFETY: `malloc_trim(0)` is thread-safe in glibc and releases unused top/mmap heap pages.
        unsafe {
            libc::malloc_trim(0);
        }
        true
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        let _ = (force, LARGE_BODY_TRIM_BYTES, TRIM_COOLDOWN_MS, &LAST_TRIM_MS);
        false
    }
}

fn busy() -> Vec<u8> {
    format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{BUSY_BODY}",
        BUSY_BODY.len()
    )
    .into_bytes()
}

/// A counting semaphore (threading.BoundedSemaphore).
pub struct Slots {
    free: Mutex<usize>,
    cv: Condvar,
}

impl Slots {
    pub fn new(n: usize) -> Slots {
        Slots { free: Mutex::new(n), cv: Condvar::new() }
    }

    pub fn acquire(&self, timeout: Option<f64>) -> bool {
        let mut free = self.free.lock().unwrap();
        let deadline = timeout.map(|t| monotonic() + t);
        loop {
            if *free > 0 {
                *free -= 1;
                return true;
            }
            let Some(d) = deadline else { return false };
            let left = d - monotonic();
            if left <= 0.0 {
                return false;
            }
            free = self.cv.wait_timeout(free, Duration::from_secs_f64(left)).unwrap().0;
        }
    }

    pub fn release(&self) {
        *self.free.lock().unwrap() += 1;
        self.cv.notify_one();
    }
}

/// ReadDeadlines: one thread shuts down connections that did not send their head and body in time.
#[derive(Default)]
pub struct Deadlines {
    map: Mutex<HashMap<u64, (f64, Arc<TcpStream>)>>,
    started: AtomicBool,
}

impl Deadlines {
    pub fn watch(self: &Arc<Self>, id: u64, stream: &Arc<TcpStream>, seconds: f64) {
        self.map.lock().unwrap().insert(id, (monotonic() + seconds, stream.clone()));
        if !self.started.swap(true, Ordering::SeqCst) {
            let me = self.clone();
            std::thread::spawn(move || loop {
                std::thread::sleep(Duration::from_secs_f64(tunables::get().watch_seconds));
                let now = monotonic();
                let late: Vec<Arc<TcpStream>> = {
                    let mut map = me.map.lock().unwrap();
                    let ids: Vec<u64> = map.iter().filter(|(_, (d, _))| *d <= now).map(|(k, _)| *k).collect();
                    ids.into_iter().filter_map(|k| map.remove(&k).map(|(_, s)| s)).collect()
                };
                for s in late {
                    let _ = s.shutdown(Shutdown::Both);
                }
            });
        }
    }

    pub fn done(&self, id: u64) {
        self.map.lock().unwrap().remove(&id);
    }
}

/// http.address_key: an IPv6 client counts as its /64; an IPv4-mapped address as its IPv4 address.
pub fn address_key(address: Option<&str>) -> String {
    let Some(a) = address else { return "None".into() };
    let base = a.split('%').next().unwrap_or(a);
    match base.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.to_string(),
        Ok(IpAddr::V6(v6)) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return v4.to_string();
            }
            let n = u128::from(v6) >> 64 << 64;
            format!("{}/64", std::net::Ipv6Addr::from(n))
        }
        Err(_) => a.to_string(),
    }
}

/// Unkeyed: the connections that have not passed the key check, oldest first.
/// (connection id, address key, start time, stream)
type UnkeyedItem = (u64, String, f64, Arc<TcpStream>);

#[derive(Default)]
pub struct Unkeyed {
    items: Mutex<Vec<UnkeyedItem>>,
}

impl Unkeyed {
    pub fn add(&self, id: u64, stream: &Arc<TcpStream>, address: Option<&str>) -> Vec<Arc<TcpStream>> {
        let now = monotonic();
        let address = address_key(address);
        let mut items = self.items.lock().unwrap();
        let old: Vec<u64> = items
            .iter()
            .filter(|(_, a, t, _)| *a == address && now - t >= tunables::get().unkeyed_grace_seconds)
            .map(|i| i.0)
            .collect();
        let n = old.len().saturating_sub(tunables::get().unkeyed_per_address.saturating_sub(1));
        let drop: Vec<u64> = old.into_iter().take(n).collect();
        let mut out = vec![];
        items.retain(|(i, _, _, s)| {
            if drop.contains(i) {
                out.push(s.clone());
                false
            } else {
                true
            }
        });
        items.push((id, address, now, stream.clone()));
        out
    }

    pub fn for_room(&self) -> Option<Arc<TcpStream>> {
        let now = monotonic();
        let mut items = self.items.lock().unwrap();
        if items.is_empty() {
            return None;
        }
        let mut counts: Vec<(String, usize)> = vec![];
        for (_, a, _, _) in items.iter() {
            match counts.iter_mut().find(|(k, _)| k == a) {
                Some(e) => e.1 += 1,
                None => counts.push((a.clone(), 1)),
            }
        }
        // max(counts, key=counts.get): the first address with the largest count.
        let mut busiest = &counts[0];
        for c in &counts {
            if c.1 > busiest.1 {
                busiest = c;
            }
        }
        let index = if busiest.1 >= 2 {
            let b = busiest.0.clone();
            items.iter().position(|(_, a, _, _)| *a == b)?
        } else {
            items.iter().position(|(_, _, t, _)| now - t >= tunables::get().unkeyed_grace_seconds)?
        };
        Some(items.remove(index).3)
    }

    pub fn keyed(&self, id: u64) {
        self.items.lock().unwrap().retain(|(i, _, _, _)| *i != id);
    }
}

/// The server side of handler_for(service).
pub struct Server {
    pub service: Arc<Service>,
    pub slots: Slots,
    pub deadlines: Arc<Deadlines>,
    pub unkeyed: Option<Unkeyed>,
    next_id: AtomicU64,
    pub stop: AtomicBool,
    /// f64 bits of time.monotonic() at the last poll of serve (the watchdog's http_alive_at).
    alive_at: AtomicU64,
}

impl Server {
    pub fn new(service: Arc<Service>) -> Arc<Server> {
        let unkeyed = service.api_key.is_some().then(Unkeyed::default);
        Arc::new(Server {
            service,
            slots: Slots::new(tunables::get().max_connections),
            deadlines: Arc::new(Deadlines::default()),
            unkeyed,
            next_id: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            alive_at: AtomicU64::new(monotonic().to_bits()),
        })
    }

    /// time.monotonic() of the last poll of the accept loop.
    pub fn alive_at(&self) -> f64 {
        f64::from_bits(self.alive_at.load(Ordering::SeqCst))
    }

    /// serve_forever on a bound listener: it polls the socket and returns within one poll after stop is set, as
    /// socketserver.serve_forever does. No wake-up connection: it would leave a TIME_WAIT socket on the port, and a
    /// process that binds the port right after the stop would fail (test_engine_exit binds it).
    pub fn serve(self: &Arc<Self>, listener: TcpListener) {
        use std::os::fd::AsRawFd;
        const POLL_MS: i32 = 50;
        let fd = listener.as_raw_fd();
        while !self.stop.load(Ordering::SeqCst) {
            self.alive_at.store(monotonic().to_bits(), Ordering::SeqCst);
            let mut item = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid pollfd for a socket that this function owns for the whole call.
            let ready = unsafe { libc::poll(&mut item, 1, POLL_MS) };
            if ready <= 0 || self.stop.load(Ordering::SeqCst) {
                continue;
            }
            let Ok((stream, _)) = listener.accept() else { continue };
            let me = self.clone();
            std::thread::spawn(move || {
                let should_trim = me.connection(stream);
                drop(me);
                if should_trim {
                    maybe_trim_heap(false);
                }
            });
        }
    }

    fn connection(self: &Arc<Self>, stream: TcpStream) -> bool {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let Ok(shared) = stream.try_clone().map(Arc::new) else { return false };
        let peer = stream.peer_addr().ok().map(|a| a.ip().to_string());
        let mut admitted = self.slots.acquire(None);
        if let Some(unkeyed) = &self.unkeyed {
            if !admitted {
                let victim = unkeyed.for_room();
                let wait = if victim.is_some() { 2.0 } else { tunables::get().unkeyed_room_wait_seconds };
                if let Some(v) = victim {
                    let _ = v.shutdown(Shutdown::Both);
                }
                admitted = self.slots.acquire(Some(wait));
            }
            if admitted {
                for v in unkeyed.add(id, &shared, peer.as_deref()) {
                    let _ = v.shutdown(Shutdown::Both);
                }
            }
        }
        if !admitted {
            let mut s = stream;
            let _ = s.write_all(&busy());
            let _ = s.shutdown(Shutdown::Write);
            return false;
        }
        let t = tunables::get();
        self.deadlines.watch(id, &shared, t.head_deadline_seconds.min(t.read_deadline_seconds));
        let should_trim = self.handle(id, stream, &shared);
        self.deadlines.done(id);
        if let Some(u) = &self.unkeyed {
            u.keyed(id);
        }
        self.slots.release();
        should_trim
    }

    fn handle(self: &Arc<Self>, id: u64, stream: TcpStream, shared: &Arc<TcpStream>) -> bool {
        let log = self.service.log.clone();
        let Ok(conn) = TcpConn::new(stream, Box::new(move |t: &str| log.stderr(t))) else { return false };
        let mut conn = Some(conn);
        let mut should_trim = false;
        loop {
            let mut c = conn.take().unwrap();
            let head = match read_head(&mut c.reader) {
                Ok(h) => h,
                Err(_) => return true, // a timeout or a reset: discard the connection and allow trim
            };
            let (incoming, error, close) = match head {
                HeadRead::Closed | HeadRead::Blank => {
                    c.shutdown();
                    return should_trim;
                }
                HeadRead::Error(e) => {
                    c.request_version = e.version.clone();
                    c.log_parts = (e.command.clone(), None, Some(e.version.clone()));
                    (Incoming { command: String::new(), path: String::new(), headers: None }, Some(e.status), true)
                }
                HeadRead::Ok(h) => {
                    self.deadlines.watch(id, shared, tunables::get().read_deadline_seconds);
                    c.request_version = h.version.clone();
                    c.log_parts = (Some(h.command.clone()), Some(h.path.clone()), Some(h.version.clone()));
                    let close = h.close;
                    (Incoming { command: h.command, path: h.path, headers: h.headers }, None, close)
                }
            };
            if let Some(h) = incoming.headers.as_ref() {
                if h.get("Expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue"))
                    && c.request_version.as_str() >= "HTTP/1.1"
                {
                    let _ = c.stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                }
            }
            let wire = Wire {
                conn: Box::new(c),
                response_started: false,
                close_connection: close,
                last_write: monotonic(),
                jobs: vec![],
                client_request_id: None,
                log: self.service.log.clone(),
                canary: self.service.canary_header,
            };
            let declared_len = crate::handler::declared_length(incoming.headers.as_ref());
            let is_post = incoming.command == "POST";
            // Scope `handler` so `api_body`, `req`, `output`, and `adapter` drop before any keep-alive heap trim.
            let (wire, close, trim_this) = {
                let mut handler = Handler::new(&self.service, wire, incoming);
                let deadlines = self.deadlines.clone();
                handler.on_read = Some(Box::new(move || deadlines.done(id)));
                if let Some(unkeyed) = &self.unkeyed {
                    handler.on_keyed = Some(Box::new(move || unkeyed.keyed(id)));
                }
                crate::rpc::count_request();
                match error {
                    Some(status) => handler.send_error(status),
                    None => handler.dispatch(),
                }
                let close = handler.wire.close_connection;
                let trim_this = should_trim_request(
                    is_post,
                    declared_len,
                    error.is_some(),
                    handler.wire.response_started,
                    handler.body_read,
                );
                (handler.wire, close, trim_this)
            };
            let raw: Box<dyn std::any::Any> = wire.conn.into_any();
            let tcp = raw.downcast::<TcpConn>().expect("a TCP connection");
            if close {
                tcp.shutdown();
                return should_trim || trim_this;
            }
            if trim_this {
                maybe_trim_heap(false);
                should_trim = false;
            }
            conn = Some(*tcp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn mapped_ipv4_and_ipv6_subnets_share_client_counts(ip in any::<u32>(), suffix in any::<u64>()) {
            let v4 = std::net::Ipv4Addr::from(ip);
            prop_assert_eq!(address_key(Some(&v4.to_ipv6_mapped().to_string())), v4.to_string());
            let prefix = (0x20010db8_u128 << 96) | ((ip as u128) << 64);
            let scoped = format!("{}%eth0", std::net::Ipv6Addr::from(prefix | suffix as u128));
            prop_assert_eq!(address_key(Some(&scoped)), format!("{}/64", std::net::Ipv6Addr::from(prefix)));
        }

        #[test]
        fn slot_balance_matches_admissions(capacity in 1usize..16, actions in prop::collection::vec(any::<bool>(), 1..96)) {
            let slots = Slots::new(capacity);
            let mut active = 0;
            for acquire in actions {
                if acquire {
                    let admitted = slots.acquire(None);
                    prop_assert_eq!(admitted, active < capacity);
                    active += usize::from(admitted);
                } else if active > 0 {
                    slots.release();
                    active -= 1;
                }
                prop_assert_eq!(*slots.free.lock().unwrap() + active, capacity);
            }
        }
    }

    #[test]
    fn arena_env_override_honors_malloc_arena_max_and_glibc_tunables() {
        assert!(!has_arena_env_override(None, None));
        assert!(!has_arena_env_override(Some(""), Some("")));
        assert!(has_arena_env_override(Some("4"), None));
        assert!(has_arena_env_override(None, Some("glibc.malloc.arena_max=4")));
        assert!(!has_arena_env_override(None, Some("glibc.malloc.mmap_threshold=131072")));
    }

    #[test]
    fn should_trim_request_skips_small_health_and_triggers_on_large_or_aborted_requests() {
        // Small GET /health or GET /v1/models probes must not trigger malloc_trim.
        assert!(!should_trim_request(false, None, false, true, false));
        assert!(!should_trim_request(false, Some(0), false, true, false));
        // Normal small POST (< 64 KiB) with a started response does not trim.
        assert!(!should_trim_request(true, Some(1024), false, true, true));
        // Large POST (>= 64 KiB, e.g. oversized_tool_spec or 32K prompt) trims.
        assert!(should_trim_request(true, Some(LARGE_BODY_TRIM_BYTES), false, true, true));
        // Protocol error trims.
        assert!(should_trim_request(false, None, true, true, false));
        // Aborted POST (disconnect before response, e.g. prefill_disconnect) trims.
        assert!(should_trim_request(true, Some(2048), false, false, true));
        // Chunked POST without Content-Length trims.
        assert!(should_trim_request(true, None, false, true, true));
    }

    #[test]
    fn maybe_trim_heap_throttles_back_to_back_calls() {
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            assert!(maybe_trim_heap(true), "forced heap trim must execute on Linux glibc");
            assert!(!maybe_trim_heap(false), "immediate non-forced trim should be throttled");
        }
    }
}
