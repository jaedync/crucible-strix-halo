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
const MAX_UNKEYED_WAITERS: usize = 64;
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
        *self.free.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.cv.notify_one();
    }
}

/// ReadDeadlines: one thread shuts down connections that did not send their head and body in time.
#[derive(Default)]
pub struct Deadlines {
    map: Mutex<HashMap<u64, (f64, Arc<TcpStream>)>>,
    started: AtomicBool,
    #[cfg(test)]
    watch_seconds_override: Option<f64>,
}

impl Deadlines {
    pub fn watch(self: &Arc<Self>, id: u64, stream: &Arc<TcpStream>, seconds: f64) {
        self.map.lock().unwrap_or_else(|e| e.into_inner()).insert(id, (monotonic() + seconds, stream.clone()));
        if !self.started.swap(true, Ordering::SeqCst) {
            let me = self.clone();
            let spawned = std::thread::Builder::new().name("http-deadlines".into()).spawn(move || loop {
                #[cfg(test)]
                let sleep_s = me.watch_seconds_override.unwrap_or_else(|| tunables::get().watch_seconds);
                #[cfg(not(test))]
                let sleep_s = tunables::get().watch_seconds;
                std::thread::sleep(Duration::from_secs_f64(sleep_s));
                let now = monotonic();
                let late: Vec<Arc<TcpStream>> = {
                    let mut map = me.map.lock().unwrap_or_else(|e| e.into_inner());
                    let ids: Vec<u64> = map.iter().filter(|(_, (d, _))| *d <= now).map(|(k, _)| *k).collect();
                    ids.into_iter().filter_map(|k| map.remove(&k).map(|(_, s)| s)).collect()
                };
                for s in late {
                    let _ = s.shutdown(Shutdown::Both);
                }
            });
            if spawned.is_err() {
                self.started.store(false, Ordering::SeqCst);
            }
        }
    }

    pub fn done(&self, id: u64) {
        self.map.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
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
        self.items.lock().unwrap_or_else(|e| e.into_inner()).retain(|(i, _, _, _)| *i != id);
    }
}

fn send_busy(mut stream: TcpStream, nonblocking: bool) {
    if nonblocking {
        let _ = stream.set_nonblocking(true);
    }
    let _ = stream.write_all(&busy());
    let _ = stream.shutdown(Shutdown::Write);
}

/// RAII guard that releases a connection slot (and its deadline / unkeyed entries once armed),
/// even when `Server::handle` unwinds on a panic.
struct SlotPermit {
    server: Arc<Server>,
    id: Option<u64>,
}

impl SlotPermit {
    fn new(server: Arc<Server>) -> Self {
        Self { server, id: None }
    }

    fn arm(&mut self, id: u64) {
        self.id = Some(id);
    }
}

impl Drop for SlotPermit {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            self.server.deadlines.done(id);
            if let Some(u) = &self.server.unkeyed {
                u.keyed(id);
            }
        }
        self.server.slots.release();
    }
}

/// RAII guard for a bounded pre-admission waiter thread under `--api-key-file`.
struct WaiterPermit(Arc<Server>);

impl Drop for WaiterPermit {
    fn drop(&mut self) {
        self.0.waiters.release();
    }
}

/// Per-request inputs passed from `Server::handle_with` into the HTTP request dispatcher.
struct DispatchCtx<'a> {
    service: &'a Service,
    wire: Wire,
    incoming: Incoming,
    error: Option<u16>,
    on_read: Box<dyn FnMut() + 'a>,
    on_keyed: Option<Box<dyn FnMut() + 'a>>,
}

fn dispatch_handler(ctx: DispatchCtx<'_>) -> (Wire, bool, bool) {
    let declared_len = crate::handler::declared_length(ctx.incoming.headers.as_ref());
    let is_post = ctx.incoming.command == "POST";
    let mut handler = Handler::new(ctx.service, ctx.wire, ctx.incoming);
    handler.on_read = Some(ctx.on_read);
    handler.on_keyed = ctx.on_keyed;
    crate::rpc::count_request();
    match ctx.error {
        Some(status) => handler.send_error(status),
        None => handler.dispatch(),
    }
    let close = handler.wire.close_connection;
    let trim_this = should_trim_request(
        is_post,
        declared_len,
        ctx.error.is_some(),
        handler.wire.response_started,
        handler.body_read,
    );
    (handler.wire, close, trim_this)
}

/// The server side of handler_for(service).
pub struct Server {
    pub service: Arc<Service>,
    pub slots: Slots,
    pub waiters: Slots,
    pub deadlines: Arc<Deadlines>,
    pub unkeyed: Option<Unkeyed>,
    next_id: AtomicU64,
    pub stop: AtomicBool,
    /// f64 bits of time.monotonic() at the last poll of serve (the watchdog's http_alive_at).
    alive_at: AtomicU64,
    #[cfg(test)]
    tunables_override: Option<tunables::Tunables>,
}

impl Server {
    pub fn new(service: Arc<Service>) -> Arc<Server> {
        let unkeyed = service.api_key.is_some().then(Unkeyed::default);
        let max_connections = tunables::get().max_connections;
        Arc::new(Server {
            service,
            slots: Slots::new(max_connections),
            waiters: Slots::new(max_connections.min(MAX_UNKEYED_WAITERS)),
            deadlines: Arc::new(Deadlines::default()),
            unkeyed,
            next_id: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            alive_at: AtomicU64::new(monotonic().to_bits()),
            #[cfg(test)]
            tunables_override: None,
        })
    }

    fn tunables(&self) -> tunables::Tunables {
        #[cfg(test)]
        if let Some(t) = self.tunables_override {
            return t;
        }
        tunables::get()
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
            self.dispatch_accepted(stream);
        }
    }

    fn dispatch_accepted(self: &Arc<Self>, stream: TcpStream) {
        self.dispatch_accepted_with(stream, |task| {
            std::thread::Builder::new().name("http-conn".into()).spawn(task).map(|_| ())
        });
    }

    /// Acquire a connection slot (or bounded unkeyed-eviction waiter permit) before creating a thread,
    /// returning HTTP 503 instead of panicking if capacity is exhausted or OS thread creation fails.
    fn dispatch_accepted_with<F>(self: &Arc<Self>, stream: TcpStream, spawn: F)
    where
        F: FnOnce(Box<dyn FnOnce() + Send>) -> std::io::Result<()>,
    {
        if self.slots.acquire(None) {
            let permit = SlotPermit::new(self.clone());
            let me = self.clone();
            let fallback = stream.try_clone().ok();
            let task: Box<dyn FnOnce() + Send> = Box::new(move || {
                let should_trim = me.connection_with_permit(stream, permit);
                drop(me);
                if should_trim {
                    maybe_trim_heap(false);
                }
            });
            if let Err(err) = spawn(task) {
                self.service.log.stderr(&format!("server error: failed to spawn connection thread: {err}\n"));
                if let Some(s) = fallback {
                    send_busy(s, true);
                }
            }
            return;
        }
        if self.unkeyed.is_some() && self.waiters.acquire(None) {
            let waiter = WaiterPermit(self.clone());
            let me = self.clone();
            let fallback = stream.try_clone().ok();
            let task: Box<dyn FnOnce() + Send> = Box::new(move || {
                let should_trim = me.connection_waiting(stream, waiter);
                drop(me);
                if should_trim {
                    maybe_trim_heap(false);
                }
            });
            if let Err(err) = spawn(task) {
                self.service.log.stderr(&format!("server error: failed to spawn connection thread: {err}\n"));
                if let Some(s) = fallback {
                    send_busy(s, true);
                }
            }
            return;
        }
        send_busy(stream, true);
    }

    #[cfg(test)]
    fn connection(self: &Arc<Self>, stream: TcpStream) -> bool {
        if self.slots.acquire(None) {
            return self.connection_with_permit(stream, SlotPermit::new(self.clone()));
        }
        if let Some(permit) = self.acquire_slot_after_unkeyed_eviction() {
            return self.connection_with_permit(stream, permit);
        }
        send_busy(stream, false);
        false
    }

    fn connection_waiting(self: &Arc<Self>, stream: TcpStream, waiter: WaiterPermit) -> bool {
        let permit = self.acquire_slot_after_unkeyed_eviction();
        drop(waiter);
        match permit {
            Some(permit) => self.connection_with_permit(stream, permit),
            None => {
                send_busy(stream, false);
                false
            }
        }
    }

    fn acquire_slot_after_unkeyed_eviction(self: &Arc<Self>) -> Option<SlotPermit> {
        let unkeyed = self.unkeyed.as_ref()?;
        let victim = unkeyed.for_room();
        let wait = if victim.is_some() { 2.0 } else { self.tunables().unkeyed_room_wait_seconds };
        if let Some(v) = victim {
            let _ = v.shutdown(Shutdown::Both);
        }
        self.slots.acquire(Some(wait)).then(|| SlotPermit::new(self.clone()))
    }

    fn connection_with_permit(self: &Arc<Self>, stream: TcpStream, mut permit: SlotPermit) -> bool {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let Ok(shared) = stream.try_clone().map(Arc::new) else { return false };
        let peer = stream.peer_addr().ok().map(|a| a.ip().to_string());
        permit.arm(id);
        if let Some(unkeyed) = &self.unkeyed {
            for v in unkeyed.add(id, &shared, peer.as_deref()) {
                let _ = v.shutdown(Shutdown::Both);
            }
        }
        let t = self.tunables();
        self.deadlines.watch(id, &shared, t.head_deadline_seconds.min(t.read_deadline_seconds));
        self.handle(id, stream, &shared)
    }

    fn handle(self: &Arc<Self>, id: u64, stream: TcpStream, shared: &Arc<TcpStream>) -> bool {
        self.handle_with(id, stream, shared, dispatch_handler)
    }

    fn handle_with<F>(self: &Arc<Self>, id: u64, stream: TcpStream, shared: &Arc<TcpStream>, mut dispatch: F) -> bool
    where
        F: FnMut(DispatchCtx<'_>) -> (Wire, bool, bool),
    {
        let log = self.service.log.clone();
        let Ok(conn) = TcpConn::new(stream, Box::new(move |t: &str| log.stderr(t))) else { return false };
        let mut conn = Some(conn);
        let mut should_trim = false;
        loop {
            let t = self.tunables();
            self.deadlines.watch(id, shared, t.head_deadline_seconds.min(t.read_deadline_seconds));
            let Some(mut c) = conn.take() else { return should_trim };
            c.pending_continue = false;
            let head = match read_head(&mut c.reader) {
                Ok(h) => h,
                Err(_) => {
                    self.deadlines.done(id);
                    return true; // a timeout or a reset: discard the connection and allow trim
                }
            };
            let (incoming, error, close) = match head {
                HeadRead::Closed | HeadRead::Blank => {
                    self.deadlines.done(id);
                    c.shutdown();
                    return should_trim;
                }
                HeadRead::Error(e) => {
                    self.deadlines.done(id);
                    c.request_version = e.version.clone();
                    c.log_parts = (e.command.clone(), None, Some(e.version.clone()));
                    (Incoming { command: String::new(), path: String::new(), headers: None }, Some(e.status), true)
                }
                HeadRead::Ok(h) => {
                    self.deadlines.watch(id, shared, t.read_deadline_seconds);
                    c.request_version = h.version.clone();
                    c.log_parts = (Some(h.command.clone()), Some(h.path.clone()), Some(h.version.clone()));
                    let close = h.close;
                    (Incoming { command: h.command, path: h.path, headers: h.headers }, None, close)
                }
            };
            // Defer `100 Continue` until `TcpConn::read_body` runs after host, auth, route, and framing checks pass.
            c.pending_continue = error.is_none()
                && incoming.command == "POST"
                && c.request_version.as_str() >= "HTTP/1.1"
                && incoming
                    .headers
                    .as_ref()
                    .is_some_and(|h| h.get("Expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")));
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
            // Scope `dispatch` so `api_body`, `req`, `output`, and `adapter` drop before any keep-alive heap trim.
            let deadlines = self.deadlines.clone();
            let on_read: Box<dyn FnMut()> = Box::new(move || deadlines.done(id));
            let on_keyed: Option<Box<dyn FnMut() + '_>> =
                self.unkeyed.as_ref().map(|unkeyed| Box::new(move || unkeyed.keyed(id)) as Box<dyn FnMut() + '_>);
            let (wire, close, trim_this) = dispatch(DispatchCtx {
                service: &self.service,
                wire,
                incoming,
                error,
                on_read,
                on_keyed,
            });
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

    struct TestBackend {
        panic_on_fatal: bool,
    }

    impl crate::traits::Backend for TestBackend {
        fn submit(
            &self,
            _ids: &[i64],
            _request: &crate::request::Request,
            _options: &crucible_chat::Dict,
        ) -> crate::error::Res<crate::traits::JobRef> {
            Err(crate::error::ApiError::status("unused", 500).into())
        }

        fn fatal(&self) -> crucible_chat::Value {
            if self.panic_on_fatal {
                panic!("simulated handler panic");
            }
            crucible_chat::Value::Null
        }
    }

    struct TestTokenizer;

    impl crate::traits::Tokenizer for TestTokenizer {
        fn has(&self, _name: &str) -> bool {
            false
        }
        fn flag(&self, _name: &str) -> bool {
            false
        }
        fn encode(&self, _request: &crate::request::Request) -> crate::error::Res<Vec<i64>> {
            Ok(vec![1, 2, 3])
        }
        fn encode_images(&self, _request: &crate::request::Request) -> crate::error::Res<(Vec<i64>, Vec<i64>)> {
            Ok((vec![1, 2, 3], vec![]))
        }
        fn render_chat(&self, _request: &crate::request::Request) -> crate::error::Res<String> {
            Ok(String::new())
        }
        fn stream(&self) -> crate::error::Res<crate::traits::StreamState> {
            Ok(crate::traits::StreamState::Value(crucible_chat::Value::Null))
        }
        fn step(&self, _stream: &crate::traits::StreamState, _token: i64) -> crate::error::Res<String> {
            Ok(String::new())
        }
        fn decode(&self, _ids: &[i64]) -> crate::error::Res<String> {
            Ok(String::new())
        }
    }

    struct QuietLog;

    impl crate::service::Log for QuietLog {
        fn emit(&self, _line: &str) {}
        fn stderr(&self, _text: &str) {}
    }

    struct StaticKeyGate(&'static str);

    impl crate::service::KeyGate for StaticKeyGate {
        fn check(&self, headers: &crate::conn::Headers) -> Result<(), crate::error::ApiError> {
            let expected = format!("Bearer {}", self.0);
            if headers.get("Authorization") == Some(expected.as_str()) {
                Ok(())
            } else {
                let mut err = crate::error::ApiError::status("A valid API key is required.", 401);
                err.kind = Some("authentication_error".into());
                Err(err)
            }
        }
    }

    fn test_service(
        panic_on_fatal: bool,
        api_key: Option<&'static str>,
        allowed_hosts: Option<Vec<(String, Option<String>)>>,
    ) -> Arc<Service> {
        Arc::new(Service::new(
            Arc::new(TestBackend { panic_on_fatal }),
            Arc::new(TestTokenizer),
            crate::service::ServiceOptions { allowed_hosts, ..Default::default() },
            api_key.map(|k| Arc::new(StaticKeyGate(k)) as Arc<dyn crate::service::KeyGate>),
            None,
            Arc::new(QuietLog),
        ))
    }

    fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server_side, _) = listener.accept().unwrap();
        (client, server_side)
    }

    #[test]
    fn uma_cli_01_connection_panic_releases_slot_deadline_and_unkeyed() {
        let service = test_service(true, Some("secret"), None);
        let server = Arc::new(Server {
            service,
            slots: Slots::new(1),
            waiters: Slots::new(1),
            deadlines: Arc::new(Deadlines::default()),
            unkeyed: Some(Unkeyed::default()),
            next_id: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            alive_at: AtomicU64::new(monotonic().to_bits()),
            tunables_override: None,
        });
        let (mut client, server_side) = tcp_pair();
        client
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| server.connection(server_side)));
        assert!(panicked.is_err(), "simulated handler panic must unwind");
        assert!(server.slots.acquire(None), "connection slot must not leak on handler panic");
        server.slots.release();
        assert!(server.deadlines.map.lock().unwrap().is_empty(), "deadline entry must clear on panic");
        assert!(
            server.unkeyed.as_ref().unwrap().items.lock().unwrap().is_empty(),
            "unkeyed entry must clear on panic"
        );
    }

    #[test]
    fn uma_cli_01_bounded_spawn_and_spawn_failure_return_503_without_panicking() {
        use std::io::Read;

        // 1. OS thread spawn failure writes HTTP 503, does not panic, and releases the pre-acquired slot.
        let server = Arc::new(Server {
            service: test_service(false, None, None),
            slots: Slots::new(1),
            waiters: Slots::new(1),
            deadlines: Arc::new(Deadlines::default()),
            unkeyed: None,
            next_id: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            alive_at: AtomicU64::new(monotonic().to_bits()),
            tunables_override: None,
        });
        let (mut client, server_side) = tcp_pair();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        server.dispatch_accepted_with(server_side, |_| Err(std::io::Error::other("EAGAIN")));
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 503 Service Unavailable"), "{resp}");
        assert!(server.slots.acquire(None), "failed thread spawn must release pre-acquired slot");

        // 2. When slots are exhausted without --api-key-file, excess connections return 503 without spawning.
        let (mut client2, server_side2) = tcp_pair();
        client2.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut spawned = false;
        server.dispatch_accepted_with(server_side2, |_| {
            spawned = true;
            Ok(())
        });
        assert!(!spawned, "saturated unkeyed-off server must reject with 503 before spawning");
        let mut resp2 = String::new();
        client2.read_to_string(&mut resp2).unwrap();
        assert!(resp2.starts_with("HTTP/1.1 503 Service Unavailable"), "{resp2}");
        server.slots.release();

        // 3. With --api-key-file, when both slots and bounded waiters are exhausted, reject 503 without spawning.
        let keyed = Arc::new(Server {
            service: test_service(false, Some("secret"), None),
            slots: Slots::new(1),
            waiters: Slots::new(1),
            deadlines: Arc::new(Deadlines::default()),
            unkeyed: Some(Unkeyed::default()),
            next_id: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            alive_at: AtomicU64::new(monotonic().to_bits()),
            tunables_override: None,
        });
        assert!(keyed.slots.acquire(None));
        assert!(keyed.waiters.acquire(None));
        let (mut client3, server_side3) = tcp_pair();
        client3.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut spawned_keyed = false;
        keyed.dispatch_accepted_with(server_side3, |_| {
            spawned_keyed = true;
            Ok(())
        });
        assert!(!spawned_keyed, "saturated waiters must reject with 503 before spawning");
        let mut resp3 = String::new();
        client3.read_to_string(&mut resp3).unwrap();
        assert!(resp3.starts_with("HTTP/1.1 503 Service Unavailable"), "{resp3}");
        keyed.waiters.release();
        keyed.slots.release();
    }

    fn keep_alive_ok_dispatch(mut ctx: DispatchCtx<'_>) -> (Wire, bool, bool) {
        // Mirror Handler::do_get disarming Deadlines once the request is read, while keeping the
        // HTTP/1.1 connection open so Server::handle loops to Request 2.
        (ctx.on_read)();
        if let Some(status) = ctx.error {
            ctx.wire.send_response(status);
            ctx.wire.send_header("Content-Length", "0");
            ctx.wire.send_header("Connection", "close");
            let _ = ctx.wire.end_headers();
            return (ctx.wire, true, false);
        }
        ctx.wire.send_response(200);
        ctx.wire.send_header("Content-Length", "2");
        ctx.wire.send_header("Connection", "keep-alive");
        let _ = ctx.wire.end_headers();
        let _ = ctx.wire.write(b"ok");
        let close = ctx.wire.close_connection;
        (ctx.wire, close, false)
    }

    fn read_http_200_ok_body(client: &mut TcpStream) {
        use std::io::Read;
        let mut buf = Vec::new();
        let mut chunk = [0u8; 512];
        loop {
            let n = client.read(&mut chunk).unwrap();
            assert!(n > 0, "unexpected EOF reading Request 1 response: {}", String::from_utf8_lossy(&buf));
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                if buf.len() >= pos + 4 + 2 {
                    assert!(String::from_utf8_lossy(&buf).starts_with("HTTP/1.1 200 OK"));
                    assert_eq!(&buf[pos + 4..pos + 6], b"ok");
                    return;
                }
            }
        }
    }

    #[test]
    fn uma_cli_02_keep_alive_request_2_slowloris_times_out_and_clears_cleanly() {
        use std::io::Read;

        let fast_tunables = tunables::Tunables {
            max_connections: 1,
            head_deadline_seconds: 0.08,
            read_deadline_seconds: 0.5,
            watch_seconds: 0.02,
            ..tunables::DEFAULT
        };
        let server = Arc::new(Server {
            service: test_service(false, None, None),
            slots: Slots::new(1),
            waiters: Slots::new(1),
            deadlines: Arc::new(Deadlines {
                map: Mutex::new(HashMap::new()),
                started: AtomicBool::new(false),
                watch_seconds_override: Some(0.02),
            }),
            unkeyed: None,
            next_id: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            alive_at: AtomicU64::new(monotonic().to_bits()),
            tunables_override: Some(fast_tunables),
        });

        // Request 1 completes on keep-alive and disarms Deadlines; Request 2 trickles headers and must time out.
        let (mut client, server_side) = tcp_pair();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let shared = Arc::new(server_side.try_clone().unwrap());
        let srv = server.clone();
        let worker = std::thread::spawn(move || srv.handle_with(1, server_side, &shared, keep_alive_ok_dispatch));

        client
            .write_all(b"GET /first HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
            .unwrap();
        read_http_200_ok_body(&mut client);

        client.write_all(b"GET /second HTTP/1.1\r\nX-Slow: ").unwrap();
        let mut tail = [0u8; 64];
        match client.read(&mut tail) {
            Ok(0) => {}
            Err(e) if matches!(e.kind(), std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted) => {}
            other => panic!("Request 2 Slowloris must be closed by Deadlines, got {other:?}"),
        }
        worker.join().unwrap();
        drop(client);
        assert!(server.deadlines.map.lock().unwrap().is_empty(), "deadline map must be empty after timeout");

        // HeadRead::Closed, HeadRead::Blank, and HeadRead::Error on Request 2 must also leave Deadlines clear.
        for (idx, second) in [&b""[..], &b"\r\n"[..], &b"BAD\r\n"[..]].into_iter().enumerate() {
            let (mut c, s_side) = tcp_pair();
            c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let sh = Arc::new(s_side.try_clone().unwrap());
            let srv = server.clone();
            let id = (idx + 2) as u64;
            let w = std::thread::spawn(move || srv.handle_with(id, s_side, &sh, keep_alive_ok_dispatch));

            c.write_all(b"GET /first HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n").unwrap();
            read_http_200_ok_body(&mut c);
            if !second.is_empty() {
                c.write_all(second).unwrap();
            }
            let _ = c.shutdown(Shutdown::Write);
            let mut drain = Vec::new();
            let _ = c.read_to_end(&mut drain);
            w.join().unwrap();
            drop(c);
            assert!(server.deadlines.map.lock().unwrap().is_empty(), "deadlines must clear for {second:?}");
        }
    }

    #[test]
    fn uma_cli_02_keep_alive_request_2_arms_deadline_before_read_head() {
        let server = Server::new(test_service(false, None, None));
        let (mut client, server_side) = tcp_pair();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let shared = Arc::new(server_side.try_clone().unwrap());
        let srv = server.clone();
        let worker = std::thread::spawn(move || srv.handle_with(7, server_side, &shared, keep_alive_ok_dispatch));

        client
            .write_all(b"GET /first HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
            .unwrap();
        read_http_200_ok_body(&mut client);

        // Begin trickling Request 2 headers without finishing the header block.
        client.write_all(b"GET /second HTTP/1.1\r\nX-Slow: ").unwrap();
        let until = std::time::Instant::now() + Duration::from_millis(500);
        let mut armed = false;
        while std::time::Instant::now() < until {
            if server.deadlines.map.lock().unwrap().contains_key(&7) {
                armed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(client);
        worker.join().unwrap();
        assert!(armed, "Request 2 on a keep-alive connection must re-arm Deadlines before read_head");
        assert!(server.deadlines.map.lock().unwrap().is_empty(), "Deadlines must clear when Request 2 closes");
    }

    #[test]
    fn uma_cli_03_expect_100_continue_waits_for_host_and_auth() {
        use std::io::Read;
        let service = test_service(false, Some("secret"), Some(vec![("allowed.example".into(), None)]));
        let server = Server::new(service);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let running = server.clone();
        let accept = std::thread::spawn(move || running.serve(listener));

        // 1. Wrong API key must receive 401 with NO 100 Continue.
        let mut unauth = TcpStream::connect(addr).unwrap();
        unauth.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        unauth
            .write_all(
                b"POST /tokenize HTTP/1.1\r\nHost: allowed.example\r\nExpect: 100-continue\r\nContent-Type: application/json\r\nContent-Length: 16\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        let mut buf = [0u8; 4096];
        let n = unauth.read(&mut buf).unwrap();
        let resp = String::from_utf8_lossy(&buf[..n]);
        assert!(!resp.contains("100 Continue"), "must not emit 100 Continue before auth: {resp}");
        assert!(resp.starts_with("HTTP/1.1 401 "), "{resp}");
        // A client waiting for permission never sends the refused body. Read through EOF before closing.
        unauth.read_to_end(&mut Vec::new()).unwrap();
        drop(unauth);

        // 2. Disallowed Host must receive 403 with NO 100 Continue.
        let mut bad_host = TcpStream::connect(addr).unwrap();
        bad_host.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        bad_host
            .write_all(
                b"POST /tokenize HTTP/1.1\r\nHost: evil.example\r\nAuthorization: Bearer secret\r\nExpect: 100-continue\r\nContent-Type: application/json\r\nContent-Length: 16\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        let n = bad_host.read(&mut buf).unwrap();
        let resp = String::from_utf8_lossy(&buf[..n]);
        assert!(!resp.contains("100 Continue"), "must not emit 100 Continue before host check: {resp}");
        assert!(resp.starts_with("HTTP/1.1 403 "), "{resp}");
        drop(bad_host);

        // 3. GET with Expect: 100-continue must not emit 100 Continue.
        let mut get_expect = TcpStream::connect(addr).unwrap();
        get_expect.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        get_expect
            .write_all(b"GET /health HTTP/1.1\r\nHost: allowed.example\r\nExpect: 100-continue\r\nConnection: close\r\n\r\n")
            .unwrap();
        let n = get_expect.read(&mut buf).unwrap();
        let resp = String::from_utf8_lossy(&buf[..n]);
        assert!(!resp.contains("100 Continue"), "GET must not emit 100 Continue: {resp}");
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        drop(get_expect);

        let mut get_error = TcpStream::connect(addr).unwrap();
        get_error.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        get_error.write_all(b"GET /missing HTTP/1.1\r\nHost: allowed.example\r\nAuthorization: Bearer secret\r\nContent-Length: 16\r\n\r\n").unwrap();
        let mut reply = String::new();
        get_error.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 404 "), "{reply}");

        // 4. Valid auth + allowed Host + POST framing must emit 100 Continue, then 200 OK once body arrives.
        let payload = br#"{"content":"hi"}"#;
        let mut ok = TcpStream::connect(addr).unwrap();
        ok.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        write!(
            ok,
            "POST /tokenize HTTP/1.1\r\nHost: allowed.example\r\nAuthorization: Bearer secret\r\nExpect: 100-continue\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        )
        .unwrap();
        let n = ok.read(&mut buf).unwrap();
        let first = String::from_utf8_lossy(&buf[..n]);
        assert!(first.starts_with("HTTP/1.1 100 Continue\r\n\r\n"), "expected 100 Continue: {first}");
        ok.write_all(payload).unwrap();
        let mut rest = String::new();
        ok.read_to_string(&mut rest).unwrap();
        assert!(rest.starts_with("HTTP/1.1 200 OK"), "expected 200 OK after body: {rest}");

        server.stop.store(true, Ordering::SeqCst);
        accept.join().unwrap();
    }
}
