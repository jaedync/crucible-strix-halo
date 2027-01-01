//! ThreadingHTTPServer with the Handler of server/http.py: one thread per connection, the connection slots
//! (MAX_CONNECTIONS), the read deadlines (RA-7) and the pool of connections without the key (Unkeyed).
use crate::conn::{read_head, HeadRead, TcpConn};
use crate::handler::{Handler, Incoming};
use crate::pyval::monotonic;
use crate::service::Service;
use crate::tunables;
use crate::wire::Wire;
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::net::{IpAddr, Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

#[cfg(all(test, target_os = "linux"))]
#[path = "../../../tests/formal/http-listener-conn/replay.rs"]
mod model_replay;
#[cfg(all(test, target_os = "linux"))]
use model_replay::{step, wait_limit};

/// The model replay stops a thread here, between two locked steps.
#[cfg(not(all(test, target_os = "linux")))]
fn step(_at: &'static str) {}
/// The model replay sets the time limit of a waiter.
#[cfg(not(all(test, target_os = "linux")))]
fn wait_limit(seconds: f64) -> f64 {
    seconds
}

const BUSY_BODY: &str =
    r#"{"error":{"message":"Too many connections. Try again later.","type":"server_error","param":null,"code":null}}"#;
const MAX_UNKEYED_WAITERS: usize = 64;
const LARGE_BODY_TRIM_BYTES: u64 = 64 * 1024;
const TRIM_COOLDOWN_MS: u64 = 2000;
/// The time for the handler of a victim to end and to release its slot.
const EVICTION_WAIT_SECONDS: f64 = 2.0;
/// The accept loop writes one line about failed calls in this time.
const ACCEPT_LOG_SECONDS: f64 = 10.0;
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

/// A counting semaphore (threading.BoundedSemaphore) with a line. A free slot belongs to the oldest waiter first, so a
/// later connection cannot take the slot that a waiter made free.
pub struct Slots {
    state: Mutex<SlotState>,
    cv: Condvar,
}

struct SlotState {
    free: usize,
    /// The tickets of the waiters, oldest first.
    line: VecDeque<u64>,
    next_ticket: u64,
    /// How many times a waiter went to sleep.
    #[cfg(test)]
    sleeps: usize,
}

impl Slots {
    pub fn new(n: usize) -> Slots {
        let state = SlotState {
            free: n,
            line: VecDeque::new(),
            next_ticket: 0,
            #[cfg(test)]
            sleeps: 0,
        };
        Slots { state: Mutex::new(state), cv: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, SlotState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Take a free slot that no waiter has a claim to.
    pub fn acquire(&self) -> bool {
        let mut state = self.lock();
        let open = state.free > state.line.len();
        if open {
            state.free -= 1;
        }
        open
    }

    /// Join the end of the line.
    fn join(&self) -> u64 {
        let mut state = self.lock();
        let ticket = state.next_ticket;
        state.next_ticket += 1;
        state.line.push_back(ticket);
        ticket
    }

    /// Choose a victim for this waiter, unless a free slot belongs to it. The lock covers the check and the choice, so no
    /// slot becomes free between them. Lock order: the slots, then the entries of `Unkeyed`.
    fn unless_owned<T>(&self, ticket: u64, choose: impl FnOnce() -> Option<T>) -> Option<T> {
        let state = self.lock();
        let owned = state.line.iter().position(|&t| t == ticket).is_some_and(|place| state.free > place);
        let victim = if owned { None } else { choose() };
        drop(state);
        victim
    }

    /// Wait for a slot with a ticket of `join`. The ticket leaves the line with the slot, or at the time limit.
    fn wait(&self, ticket: u64, seconds: f64) -> bool {
        let deadline = monotonic() + wait_limit(seconds);
        let mut state = self.lock();
        loop {
            let Some(place) = state.line.iter().position(|&t| t == ticket) else { return false };
            if state.free > place {
                state.free -= 1;
                state.line.remove(place);
                return true;
            }
            let left = deadline - monotonic();
            if left <= 0.0 {
                state.line.remove(place);
                return false;
            }
            #[cfg(test)]
            {
                state.sleeps += 1;
            }
            let wait = self.cv.wait_timeout(state, Duration::from_secs_f64(left));
            state = wait.unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Leave the line, also when the waiter unwinds before its wait. The places of later waiters change, so wake them.
    fn leave(&self, ticket: u64) {
        let mut state = self.lock();
        let before = state.line.len();
        state.line.retain(|&t| t != ticket);
        if state.line.len() < before {
            self.cv.notify_all();
        }
    }

    pub fn release(&self) {
        self.lock().free += 1;
        // The first of the line must wake, and the condition variable does not know who is first.
        self.cv.notify_all();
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
                me.expire(monotonic());
            });
            if spawned.is_err() {
                self.started.store(false, Ordering::SeqCst);
            }
        }
    }

    /// Shut down each connection whose time is over. The entry and the socket go under one lock: after `done`, no deadline
    /// can cut the connection, or it is already cut.
    fn expire(&self, now: f64) {
        self.map.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, (deadline, stream)| {
            let late = *deadline <= now;
            if late {
                cut(stream);
            }
            !late
        });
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

/// Shut down a connection whose entry goes. The caller holds the lock of the entry.
fn cut(stream: &TcpStream) {
    step("cut");
    let _ = stream.shutdown(Shutdown::Both);
}

/// Unkeyed: the connections that have not passed the key check, oldest first.
/// (connection id, address key, start time, stream)
type UnkeyedItem = (u64, String, f64, Arc<TcpStream>);

/// An eviction takes the entry and shuts down the socket under one lock: after `keyed`, no eviction can cut the connection,
/// or it is already cut and gets no job.
#[derive(Default)]
pub struct Unkeyed {
    items: Mutex<Vec<UnkeyedItem>>,
    #[cfg(test)]
    per_address_override: Option<usize>,
}

impl Unkeyed {
    fn per_address(&self) -> usize {
        #[cfg(test)]
        if let Some(limit) = self.per_address_override {
            return limit;
        }
        tunables::get().unkeyed_per_address
    }

    /// Add a connection, and shut down the oldest ones of its address above the limit. Returns them.
    pub fn add(&self, id: u64, stream: &Arc<TcpStream>, address: Option<&str>) -> Vec<Arc<TcpStream>> {
        let now = monotonic();
        let address = address_key(address);
        let mut items = self.items.lock().unwrap();
        let old: Vec<u64> = items
            .iter()
            .filter(|(_, a, t, _)| *a == address && now - t >= tunables::get().unkeyed_grace_seconds)
            .map(|i| i.0)
            .collect();
        let n = old.len().saturating_sub(self.per_address().saturating_sub(1));
        let drop: Vec<u64> = old.into_iter().take(n).collect();
        let mut out = vec![];
        items.retain(|(i, _, _, s)| {
            if drop.contains(i) {
                cut(s);
                out.push(s.clone());
                false
            } else {
                true
            }
        });
        items.push((id, address, now, stream.clone()));
        out
    }

    /// Shut down one connection to make room, and return it.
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
        let victim = items.remove(index).3;
        cut(&victim);
        Some(victim)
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
        step("end");
        if let Some(id) = self.id {
            self.server.deadlines.done(id);
            if let Some(u) = &self.server.unkeyed {
                u.keyed(id);
            }
        }
        step("release");
        self.server.slots.release();
    }
}

/// RAII guard for a bounded pre-admission waiter thread under `--api-key-file`, and its place in the line for a slot.
struct WaiterPermit {
    server: Arc<Server>,
    ticket: u64,
}

impl WaiterPermit {
    /// The accept loop makes the permit, so the line has the order in which the connections came.
    fn new(server: Arc<Server>) -> Self {
        let ticket = server.slots.join();
        Self { server, ticket }
    }
}

impl Drop for WaiterPermit {
    fn drop(&mut self) {
        step("leave");
        self.server.slots.leave(self.ticket);
        self.server.waiters.release();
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

/// The process or the system has no free file or no memory. The connection stays in the backlog.
fn leaves_in_backlog(error: &std::io::Error) -> bool {
    matches!(error.raw_os_error(), Some(libc::EMFILE | libc::ENFILE | libc::ENOBUFS | libc::ENOMEM))
}

/// The failed calls of the accept loop.
struct AcceptFailures {
    next_log: f64,
}

impl AcceptFailures {
    /// True when the loop must wait for a file or for memory. Writes a log line at most once in ACCEPT_LOG_SECONDS.
    fn must_wait(&mut self, error: &std::io::Error, log: &dyn crate::service::Log) -> bool {
        let waits = leaves_in_backlog(error);
        let now = monotonic();
        if waits && now >= self.next_log {
            self.next_log = now + ACCEPT_LOG_SECONDS;
            log.stderr(&format!("server error: cannot accept connections: {error}\n"));
        }
        waits
    }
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
        let mut failures = AcceptFailures { next_log: f64::NEG_INFINITY };
        while !self.stop.load(Ordering::SeqCst) {
            self.alive_at.store(monotonic().to_bits(), Ordering::SeqCst);
            let mut item = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid pollfd for a socket that this function owns for the whole call.
            let ready = unsafe { libc::poll(&mut item, 1, POLL_MS) };
            if ready <= 0 || self.stop.load(Ordering::SeqCst) {
                continue;
            }
            match listener.accept() {
                Ok((stream, _)) => self.dispatch_accepted(stream),
                Err(err) => {
                    if failures.must_wait(&err, self.service.log.as_ref()) {
                        // The next poll returns at once for the same connection, so wait here.
                        std::thread::sleep(Duration::from_millis(POLL_MS as u64));
                    }
                }
            }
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
        if self.slots.acquire() {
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
        if self.unkeyed.is_some() && self.waiters.acquire() {
            let waiter = WaiterPermit::new(self.clone());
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
        assert!(self.slots.acquire(), "a free slot");
        self.connection_with_permit(stream, SlotPermit::new(self.clone()))
    }

    fn connection_waiting(self: &Arc<Self>, stream: TcpStream, waiter: WaiterPermit) -> bool {
        let permit = self.acquire_slot_after_unkeyed_eviction(waiter.ticket);
        drop(waiter);
        match permit {
            Some(permit) => self.connection_with_permit(stream, permit),
            None => {
                send_busy(stream, false);
                false
            }
        }
    }

    fn acquire_slot_after_unkeyed_eviction(self: &Arc<Self>, ticket: u64) -> Option<SlotPermit> {
        let unkeyed = self.unkeyed.as_ref()?;
        // A slot can become free after the accept loop looked. Then the waiter needs no victim.
        let victim = self.slots.unless_owned(ticket, || {
            step("room");
            unkeyed.for_room()
        });
        let evicted = victim.is_some();
        let wait = if evicted { EVICTION_WAIT_SECONDS } else { self.tunables().unkeyed_room_wait_seconds };
        step("line");
        self.slots.wait(ticket, wait).then(|| SlotPermit::new(self.clone()))
    }

    fn connection_with_permit(self: &Arc<Self>, stream: TcpStream, mut permit: SlotPermit) -> bool {
        step("begin");
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let Ok(shared) = stream.try_clone().map(Arc::new) else { return false };
        let peer = stream.peer_addr().ok().map(|a| a.ip().to_string());
        permit.arm(id);
        if let Some(unkeyed) = &self.unkeyed {
            unkeyed.add(id, &shared, peer.as_deref());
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
            step("head");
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
            let on_keyed: Option<Box<dyn FnMut() + '_>> = self.unkeyed.as_ref().map(|unkeyed| {
                Box::new(move || {
                    unkeyed.keyed(id);
                    step("body");
                }) as Box<dyn FnMut() + '_>
            });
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
                    let admitted = slots.acquire();
                    prop_assert_eq!(admitted, active < capacity);
                    active += usize::from(admitted);
                } else if active > 0 {
                    slots.release();
                    active -= 1;
                }
                prop_assert_eq!(slots.lock().free + active, capacity);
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

    pub(super) struct TestTokenizer;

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

    pub(super) struct QuietLog;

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

    /// Both directions of the socket are shut down.
    pub(super) fn is_cut(stream: &TcpStream) -> bool {
        use std::os::fd::AsRawFd;
        let mut item = libc::pollfd { fd: stream.as_raw_fd(), events: 0, revents: 0 };
        // SAFETY: one valid pollfd for a live socket.
        unsafe { libc::poll(&mut item, 1, 0) };
        item.revents & libc::POLLHUP != 0
    }

    /// A handler thread that finds no entry of its connection must find the socket cut too. Otherwise it goes on as a
    /// request in time, and the late shutdown ends it.
    #[test]
    fn an_expired_deadline_removes_the_entry_and_cuts_the_socket_in_one_step() {
        let deadlines = Arc::new(Deadlines { watch_seconds_override: Some(0.005), ..Default::default() });
        // On a busy machine, this thread can miss the short time between the two steps of a round.
        for _ in 0..24 {
            let pairs: Vec<_> = (0..64).map(|_| tcp_pair()).collect();
            let streams: Vec<_> = pairs.iter().map(|(_, side)| Arc::new(side.try_clone().unwrap())).collect();
            for (id, stream) in (0..).zip(&streams) {
                deadlines.watch(id, stream, 0.0);
            }
            // Look at the sockets as soon as the entries are gone. A blocking lock would give the watch thread a head
            // start.
            let limit = monotonic() + 20.0;
            while !deadlines.map.try_lock().is_ok_and(|map| map.is_empty()) {
                assert!(monotonic() < limit, "the deadline thread does not run");
            }
            let open = streams.iter().filter(|stream| !is_cut(stream)).count();
            assert_eq!(open, 0, "connections without an entry and with an open socket");
        }
    }

    /// Return when waiters went to sleep `count` times.
    fn slept(slots: &Slots, count: usize) {
        let limit = monotonic() + 20.0;
        while slots.lock().sleeps < count {
            assert!(monotonic() < limit, "no waiter sleeps");
            std::thread::yield_now();
        }
    }

    /// A release can wake a waiter that is not first. The first one must wake too, and the line must move on.
    #[test]
    fn each_release_serves_the_first_waiter() {
        let slots = Arc::new(Slots::new(0));
        let tickets: Vec<u64> = (0..3).map(|_| slots.join()).collect();
        let (done, served) = std::sync::mpsc::channel();
        // The last of the line sleeps first.
        for (sleeping, &ticket) in tickets.iter().rev().enumerate() {
            let (waiting, done) = (slots.clone(), done.clone());
            std::thread::spawn(move || done.send((ticket, waiting.wait(ticket, 3600.0))));
            slept(&slots, sleeping + 1);
        }
        for ticket in tickets {
            assert!(!slots.acquire(), "a later connection waits");
            slots.release();
            assert_eq!(served.recv_timeout(Duration::from_secs(20)), Ok((ticket, true)));
        }
        slots.release();
        assert!(slots.acquire(), "the line is empty");
    }

    /// A waiter can leave while a free slot is its own, for example when it unwinds. The next one must wake.
    #[test]
    fn a_waiter_that_leaves_hands_its_slot_to_the_next() {
        let slots = Arc::new(Slots::new(0));
        let (first, second) = (slots.join(), slots.join());
        let (done, served) = std::sync::mpsc::channel();
        let waiting = slots.clone();
        std::thread::spawn(move || done.send(waiting.wait(second, 3600.0)));
        slept(&slots, 1);
        // The slot belongs to the first waiter, so the second one goes back to sleep.
        slots.release();
        slept(&slots, 2);
        slots.leave(first);
        assert_eq!(served.recv_timeout(Duration::from_secs(20)), Ok(true));
        assert!(!slots.wait(second, 0.0), "a ticket is good for one slot");
    }

    #[derive(Default)]
    struct Lines(Mutex<Vec<String>>);

    impl crate::service::Log for Lines {
        fn emit(&self, _line: &str) {}
        fn stderr(&self, text: &str) {
            self.0.lock().unwrap().push(text.into());
        }
    }

    /// The accept loop waits after each error that leaves the connection in the backlog, and writes a line in each
    /// interval of 10 seconds. Another error is the end of one connection, so the loop goes on at once.
    #[test]
    fn a_failed_accept_waits_and_writes_one_line_in_each_interval() {
        use crate::pyval::TEST_MONOTONIC;
        let previous = TEST_MONOTONIC.get();
        for code in [libc::EMFILE, libc::ENFILE, libc::ENOBUFS, libc::ENOMEM] {
            let (log, mut failures) = (Lines::default(), AcceptFailures { next_log: f64::NEG_INFINITY });
            let error = std::io::Error::from_raw_os_error(code);
            let other = std::io::Error::from_raw_os_error(libc::ECONNABORTED);
            for (time, lines) in [(100.0, 1), (100.0, 1), (109.5, 1), (110.0, 2), (119.5, 2), (120.0, 3), (500.0, 4)] {
                TEST_MONOTONIC.set(Some(time));
                assert!(!failures.must_wait(&other, &log));
                assert!(failures.must_wait(&error, &log), "{error}");
                let written = log.0.lock().unwrap();
                assert_eq!(written.len(), lines, "{error} at {time}");
                assert!(written.iter().all(|line| line.contains(&error.to_string())), "{written:?}");
            }
        }
        TEST_MONOTONIC.set(previous);
    }

    /// The server is full, and a waiter stands in line. The slot that becomes free is for the waiter, not for the next
    /// connection of the accept loop.
    #[test]
    fn a_free_slot_goes_to_the_waiter_before_a_later_connection() {
        use std::io::Read;
        let server = Arc::new(Server {
            service: test_service(false, Some("secret"), None),
            slots: Slots::new(0),
            waiters: Slots::new(2),
            deadlines: Arc::new(Deadlines::default()),
            unkeyed: Some(Unkeyed::default()),
            next_id: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            alive_at: AtomicU64::new(monotonic().to_bits()),
            tunables_override: None,
        });
        let mut tasks: Vec<Box<dyn FnOnce() + Send>> = vec![];
        let mut accept = || {
            let (mut client, server_side) = tcp_pair();
            client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            client.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
            server.dispatch_accepted_with(server_side, |task| {
                tasks.push(task);
                Ok(())
            });
            client
        };
        let first = accept();
        // The connection that had the slot ends.
        server.slots.release();
        let second = accept();
        for (mut client, task) in [first, second].into_iter().zip(tasks) {
            task();
            let mut reply = String::new();
            client.read_to_string(&mut reply).unwrap();
            assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
        }
    }

    /// A slot can become free after the accept loop looked and before the waiter looks for a victim.
    #[test]
    fn a_waiter_with_a_slot_shuts_down_no_connection() {
        let server = Arc::new(Server {
            service: test_service(false, Some("secret"), None),
            slots: Slots::new(0),
            waiters: Slots::new(1),
            deadlines: Arc::new(Deadlines::default()),
            unkeyed: Some(Unkeyed::default()),
            next_id: AtomicU64::new(3),
            stop: AtomicBool::new(false),
            alive_at: AtomicU64::new(monotonic().to_bits()),
            tunables_override: None,
        });
        // Two new connections of one address: a waiter without a slot takes the first one.
        let pairs = [tcp_pair(), tcp_pair()];
        let sides: Vec<_> = pairs.iter().map(|(_, side)| Arc::new(side.try_clone().unwrap())).collect();
        for (id, side) in (1..).zip(&sides) {
            server.unkeyed.as_ref().unwrap().add(id, side, Some("127.0.0.1"));
        }
        let (client, server_side) = tcp_pair();
        client.shutdown(Shutdown::Write).unwrap();
        let mut waiter = None;
        server.dispatch_accepted_with(server_side, |task| {
            waiter = Some(task);
            Ok(())
        });
        server.slots.release();
        waiter.expect("a thread for the waiter")();
        assert!(sides.iter().all(|side| !is_cut(side)));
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
        assert!(server.slots.acquire(), "connection slot must not leak on handler panic");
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
        assert!(server.slots.acquire(), "failed thread spawn must release pre-acquired slot");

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
        assert!(keyed.slots.acquire());
        assert!(keyed.waiters.acquire());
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
