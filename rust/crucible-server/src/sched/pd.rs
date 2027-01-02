//! Optional prompt disaggregation. The submitting HTTP thread waits for remote preparation,
//! never the decoder's batch worker. No --pd-config means no routing or prefix bookkeeping.
use super::{backend::SubmitOptions, error::SchedResult, job::SchedJob, payload::Payload, sync::lock};
use crate::request::Request;
mod control_link;
mod mtp_bounds;
use control_link::{connect_bound, ControlGate};
use mtp_bounds::{mtp_warmup_fits, producer_mtp_rows, router_mtp_rows};
use crucible_chat::{pyjson, Value};
use ring::{
    hmac,
    rand::{SecureRandom, SystemRandom},
};
use std::{
    collections::VecDeque,
    io::{self, BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    os::{
        fd::{AsRawFd, OwnedFd},
        unix::net::UnixStream,
    },
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const MAX: usize = 2 << 20;
const QUEUE_WAIT: Duration = Duration::from_secs(100);
const CHUNK_IDLE: Duration = Duration::from_secs(12);
const DRAIN: Duration = CHUNK_IDLE;

// Separate queueing from execution. A 256K Flash-Next prefill can
// exceed 110 seconds. Give it 20 seconds plus one per thousand rows.
fn prefill_budget(rows: usize) -> Duration {
    Duration::from_secs(20 + rows.div_ceil(1000) as u64)
}

struct Execution {
    total: Duration,
    idle: Duration,
}
impl Execution {
    fn for_rows(rows: usize) -> Self {
        Self { total: prefill_budget(rows), idle: CHUNK_IDLE }
    }
}

// The engine may still own a chunk when the submitter gives up. Reserve
// time for the upload, the last chunk, its send and the close boundary. The
// send has its own shorter limits in pd_wire.h: past this budget the producer
// must stop, because it cannot know the state of the engine.
fn engine_budget(rows: usize) -> Duration {
    prefill_budget(rows) + Duration::from_secs(35)
}

const UPLOAD: Duration = Duration::from_secs(5);
const HANDSHAKE: Duration = Duration::from_secs(2);
const POLL: Duration = Duration::from_millis(100);

fn invalid() -> io::Error {
    io::Error::other("PD control protocol failure")
}
fn supports_model(arch: &str, vocab: i64, layers: i64, hidden: i64) -> bool {
    super::family_policy::SchedFamilyPolicy::from_arch(arch).supports_pd_geometry(vocab, layers, hidden)
}
pub(super) fn validate_model(config: &super::backend::EngineConfig) -> SchedResult<()> {
    let m = &config.model;
    if !config.model_reported || !config.policy().supports_pd_geometry(m.vocab, m.layers, m.hidden) {
        return Err(super::error::SchedError::protocol("PD requires a supported Qwen batch engine."));
    }
    Ok(())
}
fn control_key(data: &[u8], identity: &str) -> io::Result<hmac::Key> {
    if data.len() != 32 || identity.len() != 64 || !identity.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(invalid());
    }
    let master = hmac::Key::new(hmac::HMAC_SHA256, data);
    Ok(hmac::Key::new(hmac::HMAC_SHA256, &proof(&master, b"identity", identity.as_bytes(), b"")))
}
#[derive(Clone)]
pub(super) struct Config {
    admission: Arc<Admission>,
    streams: Option<[i32; 4]>,
    transport: Transport,
    pub(super) addr: SocketAddr,
    pub(super) bind: std::net::Ipv4Addr,
    pub(super) peer: std::net::Ipv4Addr,
    pub(super) key: hmac::Key,
    pub(super) threshold: usize,
    pub(super) limit: usize,
    pub(super) mtp: bool,
    mtp_rows: Option<usize>,
    sampled: bool,
}

fn bad(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.to_owned())
}

// Separate challenge domains let the decoder diagnose incompatible
// transports before sending any prompt. Keep the original TCP transcript.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Transport {
    Tcp,
    Usb,
}
impl Transport {
    fn consumer_label(self) -> &'static [u8] {
        match self {
            Self::Tcp => b"consumer",
            Self::Usb => b"consumer-usb4stream-v1",
        }
    }
    fn label(self) -> &'static [u8] {
        match self {
            Self::Tcp => b"producer",
            Self::Usb => b"producer-usb4stream-v1",
        }
    }
}

fn transport_fds(transport: Option<&Value>) -> io::Result<Option<[i32; 4]>> {
    let Some(transport) = transport else { return Ok(None) };
    let opts = transport.as_dict().ok_or_else(|| bad("PD transport must be an object"))?;
    match opts.get("kind").and_then(Value::as_str) {
        Some("tcp") if opts.len() == 1 => return Ok(None),
        Some("usb4stream-v1") if opts.len() == 2 => {}
        _ => return Err(bad("PD transport expects tcp or usb4stream-v1 with fds")),
    }
    let mut fds = [0; 4];
    let values = opts
        .get("fds")
        .and_then(Value::as_list)
        .filter(|v| v.len() == 4)
        .ok_or_else(|| bad("PD transport needs four file descriptors"))?;
    for (i, value) in values.iter().enumerate() {
        let Value::Int(n) = value else { return Err(bad("PD descriptor must be an integer")) };
        if !(3..=i32::MAX as i64).contains(n) || fds[..i].contains(&(*n as i32)) {
            return Err(bad("PD descriptors must be distinct non-stdio file descriptors"));
        }
        fds[i] = *n as i32;
    }
    Ok(Some(fds))
}

fn descriptor_error(fd: i32) -> io::Error {
    let err = io::Error::last_os_error();
    io::Error::new(err.kind(), format!("PD transport descriptor {fd}: {err}"))
}

// The operator lends these open descriptors for the lifetime of the
// process. Never close arbitrary descriptor numbers from a configuration.
// Protect them from further exec and allow only the engine to inherit them.
fn protect_streams(fds: [i32; 4]) -> io::Result<()> {
    // Check every descriptor before changing any flags. The engine repeats
    // this with the device path, but must not inherit an unrelated file.
    for fd in fds {
        let mut info = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: fstat checks fd validity and fills the struct on success.
        let info = unsafe {
            if libc::fstat(fd, info.as_mut_ptr()) < 0 {
                return Err(descriptor_error(fd));
            }
            info.assume_init()
        };
        let kind = info.st_mode & libc::S_IFMT;
        let misc_device = kind == libc::S_IFCHR && libc::major(info.st_rdev) == 10;
        // Unit tests have no such devices and lend sockets instead.
        if !misc_device && !(cfg!(test) && kind == libc::S_IFSOCK) {
            return Err(bad(&format!("PD transport descriptor {fd} is not a USB4STREAM device")));
        }
    }
    for fd in fds {
        // SAFETY: F_SETFD takes integer arguments only and checks fd validity.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
            return Err(descriptor_error(fd));
        }
    }
    Ok(())
}

pub(super) fn inherit_streams(cmd: &mut Command, streams: Option<[i32; 4]>) {
    use std::os::unix::process::CommandExt;
    let Some(fds) = streams else { return };
    // SAFETY: the child only calls async-signal-safe fcntl and reads errno.
    // The borrowed descriptors are validated and held open by the launcher.
    unsafe {
        cmd.pre_exec(move || {
            for fd in fds {
                if libc::fcntl(fd, libc::F_SETFD, 0) < 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
}

// The two Rust entry points consume the same file. Only validated wire
// arguments reach the engine, which opens its own copy of the key.
fn parse_options(options: &mut Vec<String>, sender: bool) -> io::Result<Option<Config>> {
    let mut index = None;
    for (i, arg) in options.iter().enumerate() {
        if arg.starts_with("--pd-") && (arg != "--pd-config" || index.replace(i).is_some()) {
            return Err(bad("expected only one --pd-config FILE"));
        }
    }
    let Some(i) = index else {
        return if sender { Err(bad("pd-prefill requires --pd-config FILE")) } else { Ok(None) };
    };
    let path = options.get(i + 1).ok_or_else(|| bad("--pd-config needs a file"))?;
    let mut text = String::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(65537).read_to_string(&mut text))
        .map_err(|e| io::Error::new(e.kind(), format!("cannot read --pd-config {path:?}: {e}")))?;
    if text.len() > 65536 {
        return Err(bad("PD configuration exceeds 64 KiB"));
    }
    let (config, wire) = parse_config(&text, sender)?;
    options.splice(i..i + 2, wire);
    Ok(Some(config))
}

fn parse_config(text: &str, sender: bool) -> io::Result<(Config, Vec<String>)> {
    let strict =
        pyjson::LoadOptions { duplicates: pyjson::Duplicates::Refuse, finite_only: true, replace_surrogates: false };
    let (parsed, lone) = pyjson::loads_report(text, strict).map_err(|e| bad(&format!("invalid PD JSON: {e}")))?;
    if lone {
        return Err(bad("PD configuration contains an invalid Unicode surrogate"));
    }
    let values = parsed.as_dict().ok_or_else(|| bad("PD configuration must be a JSON object"))?;
    for name in values.keys() {
        if !matches!(
            name.as_str(),
            "role"
                | "control"
                | "bind"
                | "peer"
                | "port"
                | "key-file"
                | "identity"
                | "threshold"
                | "max-rows"
                | "mtp"
                | "sampled"
                | "transport"
        ) {
            return Err(bad(&format!("unknown PD configuration field {name:?}")));
        }
    }
    let required = |name: &str| {
        values
            .get(name)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty() && !s.contains(char::from(0)))
            .ok_or_else(|| bad(&format!("PD field {name} requires a nonempty string")))
    };
    let role = if sender { "send" } else { "recv" };
    if required("role")? != role {
        return Err(bad(&format!("expected PD role {role}")));
    }
    let number = |name: &str, default: Option<usize>, high: usize| match values.get(name) {
        Some(Value::Int(n)) if *n > 0 && *n <= high as i64 => Ok(*n as usize),
        None => default.ok_or_else(|| bad(&format!("missing PD field {name}"))),
        _ => Err(bad(&format!("PD field {name} must be an integer in 1..{high}"))),
    };
    let limit = number("max-rows", Some(23552), 262144)?;
    let threshold = number("threshold", Some(4096), 262144)?;
    if !sender && threshold > limit {
        return Err(bad("PD threshold exceeds max-rows"));
    }
    let port = number("port", None, 65534)? as u16;
    let sampled = match values.get("sampled") {
        None => false,
        Some(Value::Bool(true)) if sender => return Err(bad("PD sampled belongs on the decoder only")),
        Some(Value::Bool(v)) => *v,
        _ => return Err(bad("PD sampled must be a boolean")),
    };
    let mtp = match values.get("mtp") {
        None => false,
        Some(Value::Bool(v)) => *v,
        _ => return Err(bad("PD mtp must be a boolean")),
    };
    let addr: SocketAddr = required("control")?.parse().map_err(|_| bad("PD control requires IPv4:port"))?;
    let bind = required("bind")?;
    let peer = required("peer")?;
    for rail in [bind, peer] {
        if rail.split(',').count() != 2
            || !rail.split(',').all(|ip| ip.parse::<std::net::Ipv4Addr>().is_ok_and(|a| !a.is_unspecified()))
        {
            return Err(bad("PD bind and peer each need two comma-separated IPv4 addresses"));
        }
        // The payload is plaintext, so no path may leave the isolated link.
        if !rail.split(',').all(|ip| ip.parse::<std::net::Ipv4Addr>().is_ok_and(|a| a.is_private() || a.is_loopback()))
        {
            return Err(bad("PD bind and peer accept only private or loopback IPv4 addresses"));
        }
    }
    let producer = if sender { bind } else { peer };
    if !matches!(addr.ip(),std::net::IpAddr::V4(ip) if ip.is_private() || ip.is_loopback())
        || producer.split(',').next() != Some(addr.ip().to_string().as_str())
        || [0, port, port + 1].contains(&addr.port())
    {
        return Err(bad("PD control must use the first private producer address and a distinct nonzero port"));
    }
    let path = required("key-file")?;
    let identity = required("identity")?;
    let mut data = Vec::with_capacity(33);
    let mode = std::fs::File::open(path)
        .and_then(|f| {
            let mode = std::os::unix::fs::MetadataExt::mode(&f.metadata()?);
            f.take(33).read_to_end(&mut data)?;
            Ok(mode)
        })
        .map_err(|e| io::Error::new(e.kind(), format!("cannot read PD key-file {path:?}: {e}")))?;
    if mode & 0o077 != 0 {
        return Err(bad(&format!(
            "PD key-file {path:?} has mode {:04o}. Group and others must have no access. Use chmod 600",
            mode & 0o7777
        )));
    }
    if data.len() != 32 || data.iter().all(|b| *b == 0) {
        return Err(bad("PD key-file must contain 32 bytes of nonzero key material"));
    }
    let key = control_key(&data, identity).map_err(|_| bad("PD identity must contain 64 hex digits"))?;
    let mut wire = vec![
        "--pd-native".into(),
        role.into(),
        "--pd-bind".into(),
        bind.into(),
        "--pd-peer".into(),
        peer.into(),
        "--pd-port".into(),
        port.to_string(),
        "--pd-key-file".into(),
        path.into(),
        "--pd-identity".into(),
        identity.into(),
        "--pd-max-rows".into(),
        limit.to_string(),
    ];
    if sampled {
        wire.push("--pd-sampled".into());
    }
    if mtp {
        wire.push("--pd-mtp".into());
    }
    let streams = transport_fds(values.get("transport"))?;
    let mut transport = Transport::Tcp;
    if let Some(fds) = streams {
        transport = Transport::Usb;
        protect_streams(fds)?;
        wire.extend(["--pd-usb4-fds".into(), fds.map(|fd| fd.to_string()).join(",")]);
    }
    let first = |pair: &str| pair.split(',').next().and_then(|a| a.parse().ok()).ok_or_else(invalid);
    Ok((
        Config {
            streams,
            transport,
            addr,
            key,
            threshold,
            limit,
            mtp,
            mtp_rows: None,
            sampled,
            bind: first(bind)?,
            peer: first(peer)?,
            admission: Default::default(),
        },
        wire,
    ))
}
fn random() -> io::Result<[u8; 32]> {
    let mut nonce = [0; 32];
    SystemRandom::new().fill(&mut nonce).map_err(|_| invalid())?;
    Ok(nonce)
}
fn proof(key: &hmac::Key, label: &[u8], nonce: &[u8], data: &[u8]) -> Vec<u8> {
    let mut ctx = hmac::Context::with_key(key);
    for p in [b"crucible-control-3" as &[u8], label, nonce, data] {
        ctx.update(p)
    }
    ctx.sign().as_ref().to_vec()
}
// One producer accepts one prompt at a time. Wait in FIFO order before
// connecting so time behind a healthy prefill never spends the handshake
// budget. The queue holds only ticket numbers, no prompts or snapshots.
#[derive(Default)]
struct Admission {
    fenced: std::sync::atomic::AtomicBool,
    queue: Mutex<Queue>,
    wake: std::sync::Condvar,
    // Set once by the router. Wakes an idle decoder worker for a control.
    worker: std::sync::OnceLock<Arc<super::sync::Event>>,
}
impl Admission {
    // Either host can report the fence. Log it once and stay local.
    fn fence(&self) {
        if !self.fenced.swap(true, std::sync::atomic::Ordering::AcqRel) {
            eprintln!("pd_route USB4 group fenced; using local prefill until restart");
        }
    }
    fn wake_worker(&self) {
        if let Some(event) = self.worker.get() {
            event.set();
        }
    }
}
#[derive(Default)]
struct Queue {
    next: u64,
    tickets: VecDeque<u64>,
    retry_after: Option<Instant>,
    draining_until: Option<Instant>,
    control: VecDeque<Control>,
    // Track granted leases before HTTP publication and before a stale retry
    // reaches the worker. The permit serializes transfers through READY.
    grants: Vec<(String, i64)>,
}
// The existing FIFO permit admits only one capacity waiter. Its HTTP
// thread waits for room while the decoder worker continues normal steps.
pub(super) enum Control {
    Reserve {
        ticket: String,
        rows: usize,
        mtp: bool,
        local_need: Option<i64>,
        reply: std::sync::mpsc::SyncSender<Option<bool>>,
    },
    Cancel(String),
}

pub(super) struct Lease {
    admission: Arc<Admission>,
    ticket: String,
    outstanding: bool,
}
impl Lease {
    fn new(gate: &Arc<Admission>, ticket: String) -> Self {
        Self { admission: gate.clone(), ticket, outstanding: false }
    }
    fn wait(
        &mut self,
        rows: usize,
        mtp: bool,
        max_tokens: i64,
        until: Instant,
        gone: &mut dyn FnMut() -> bool,
    ) -> io::Result<()> {
        use std::sync::mpsc::{sync_channel, RecvTimeoutError};
        let start = Instant::now();
        let need = rows as i64 + max_tokens - 1;
        let mut polls = 0usize;
        let result: io::Result<()> = (|| loop {
            remaining(until, gone)?;
            let (reply, rx) = sync_channel(1);
            {
                let mut queue = lock(&self.admission.queue);
                if queue.control.len() >= super::batch::WAITING_LIMIT {
                    return Err(io::ErrorKind::WouldBlock.into());
                }
                polls += 1;
                self.outstanding = true;
                queue.control.push_back(Control::Reserve {
                    ticket: self.ticket.clone(),
                    rows,
                    mtp,
                    local_need: (polls > 1).then_some(need),
                    reply,
                });
            }
            self.admission.wake_worker();
            loop {
                match rx.recv_timeout(remaining(until, gone)?.min(POLL)) {
                    Ok(Some(true)) => {
                        lock(&self.admission.queue).grants.push((self.ticket.clone(), need));
                        return Ok(());
                    }
                    Ok(None) => {
                        self.outstanding = false;
                        if self.admission.fenced.load(std::sync::atomic::Ordering::Acquire) {
                            return Err(fenced());
                        }
                        return Err(bad("PD reservation refused"));
                    }
                    Ok(Some(false)) => {
                        self.outstanding = false;
                        break;
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => return Err(broken()),
                }
            }
            std::thread::sleep(remaining(until, gone)?.min(Duration::from_millis(50)));
        })();
        if polls > 1 || result.is_err() {
            let outcome = match &result {
                Ok(()) => "granted",
                Err(e) if e.kind() == io::ErrorKind::TimedOut => "timeout",
                Err(e) if e.kind() == io::ErrorKind::ConnectionAborted => "cancelled",
                Err(_) => "refused",
            };
            eprintln!(
                "pd_capacity_wait rows={rows} polls={polls} ms={:.3} outcome={outcome}",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
        result
    }

    fn attach(self, job: &SchedJob, gone: &mut dyn FnMut() -> bool) -> SchedResult<()> {
        let mut slot = lock(&job.pd_lease);
        if job.is_cancelled() || gone() {
            return Err(io::Error::from(io::ErrorKind::BrokenPipe).into());
        }
        *slot = Some(Box::new(self));
        Ok(())
    }

    pub(super) fn claim(mut self) {
        self.outstanding = false;
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        let mut queue = lock(&self.admission.queue);
        queue.grants.retain(|(ticket, _)| ticket != &self.ticket);
        if self.outstanding {
            queue.control.push_back(Control::Cancel(std::mem::take(&mut self.ticket)));
            drop(queue);
            self.admission.wake_worker();
        }
    }
}

struct Permit<'a> {
    gate: &'a Admission,
    ticket: u64,
}
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        lock(&self.gate.queue).tickets.retain(|&t| t != self.ticket);
        self.gate.wake.notify_all();
    }
}
impl Admission {
    fn enter(&self, until: Instant, gone: &mut dyn FnMut() -> bool) -> io::Result<Permit<'_>> {
        let permit = {
            let mut q = lock(&self.queue);
            if q.tickets.len() >= super::batch::WAITING_LIMIT {
                return Err(io::ErrorKind::WouldBlock.into());
            }
            let ticket = q.next;
            q.next = q.next.wrapping_add(1);
            q.tickets.push_back(ticket);
            Permit { gate: self, ticket }
        };
        loop {
            let wait = remaining(until, gone)?.min(POLL);
            let q = lock(&self.queue);
            if q.retry_after.is_some_and(|t| t > Instant::now()) {
                return Err(io::ErrorKind::WouldBlock.into());
            }
            if q.tickets.front() == Some(&permit.ticket) {
                return Ok(permit);
            }
            drop(self.wake.wait_timeout(q, wait).unwrap_or_else(|e| e.into_inner()));
        }
    }
}

fn remaining(until: Instant, gone: &mut dyn FnMut() -> bool) -> io::Result<Duration> {
    if gone() {
        return Err(io::ErrorKind::ConnectionAborted.into());
    }
    until.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()).ok_or(io::ErrorKind::TimedOut.into())
}

#[cfg(test)]
fn remote(payload: &[u8], config: &Config, gone: &mut dyn FnMut() -> bool) -> io::Result<()> {
    remote_until(payload, config, Instant::now() + QUEUE_WAIT, gone)
}

#[cfg(test)]
fn remote_until(payload: &[u8], config: &Config, until: Instant, gone: &mut dyn FnMut() -> bool) -> io::Result<()> {
    submit_until(payload, config, until, Execution::for_rows(config.limit), gone)
}

#[cfg(test)]
fn submit_until(
    payload: &[u8],
    config: &Config,
    until: Instant,
    budget: Execution,
    gone: &mut dyn FnMut() -> bool,
) -> io::Result<()> {
    submit_reserved(payload, config, until, budget, gone, |_| Ok(()))
}

fn submit_reserved(
    payload: &[u8],
    config: &Config,
    until: Instant,
    budget: Execution,
    gone: &mut dyn FnMut() -> bool,
    reserve: impl FnOnce(&mut dyn FnMut() -> bool) -> io::Result<()>,
) -> io::Result<()> {
    let _permit = config.admission.enter(until, gone)?;
    // The previous FIFO owner may have fenced the group while we waited.
    if config.admission.fenced.load(std::sync::atomic::Ordering::Acquire) {
        return Err(fenced());
    }
    reserve(gone)?;
    remaining(until, gone)?;
    let now = Instant::now();
    let draining = lock(&config.admission.queue).draining_until.take().filter(|t| *t > now);
    let handshake = draining.unwrap_or(now) + HANDSHAKE;
    let result = exchange(payload, config.addr, config.bind, (&config.key, config.transport), handshake, budget, gone);
    if let Err(error) = &result {
        if config.transport == Transport::Usb && is_fenced(error) {
            config.admission.fence();
        }
        let cancelled = gone();
        let mut q = lock(&config.admission.queue);
        if cancelled || error.kind() == io::ErrorKind::Interrupted {
            q.draining_until = Some(Instant::now() + DRAIN);
        } else if error.kind() != io::ErrorKind::WouldBlock {
            q.retry_after = Some(Instant::now() + Duration::from_secs(2));
        }
    }
    result
}

fn verify(key: &hmac::Key, label: &[u8], nonce: &[u8], data: &[u8], proof: &[u8]) -> bool {
    hmac::verify(key, &[b"crucible-control-3".as_slice(), label, nonce, data].concat(), proof).is_ok()
}

fn retryable(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted)
}

fn receive(s: &mut TcpStream, mut bytes: &mut [u8], until: Instant, gone: &mut dyn FnMut() -> bool) -> io::Result<()> {
    while !bytes.is_empty() {
        s.set_read_timeout(Some(remaining(until, gone)?.min(POLL)))?;
        match s.read(bytes) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => bytes = &mut bytes[n..],
            Err(e) if retryable(&e) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn send(s: &mut TcpStream, mut bytes: &[u8], until: Instant, gone: &mut dyn FnMut() -> bool) -> io::Result<()> {
    while !bytes.is_empty() {
        s.set_write_timeout(Some(remaining(until, gone)?.min(POLL)))?;
        match s.write(bytes) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => bytes = &bytes[n..],
            Err(e) if retryable(&e) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
fn dispatch_payload(
    payload: &[u8],
    addr: SocketAddr,
    key: hmac::Key,
    gone: &mut dyn FnMut() -> bool,
) -> io::Result<()> {
    exchange(
        payload,
        addr,
        std::net::Ipv4Addr::LOCALHOST,
        (&key, Transport::Tcp),
        Instant::now() + HANDSHAKE,
        Execution::for_rows(23552),
        gone,
    )
}

// A signed row count is progress only if it advances. Bind every frame
// to this exact request and handshake, including the terminal states.
const READY: u32 = 0;
const REFUSED: u32 = u32::MAX;
const FENCED: u32 = u32::MAX - 1;
// An older decoder reads this value as invalid progress, which starts the same cooldown.
const TRANSFER_FAILED: u32 = u32::MAX - 2;
// The engine reports both texts in batch_session_prefill.h.
const FENCED_MESSAGE: &str = "USB4 group fenced";
const TRANSFER_FAILED_MESSAGE: &str = "PD transfer failed";

// Distinguish an authenticated terminal status from transient control
// errors. A TCP disconnect by itself must not disable remote routing.
#[derive(Debug)]
struct Fenced;
impl std::fmt::Display for Fenced {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(FENCED_MESSAGE)
    }
}
impl std::error::Error for Fenced {}
fn fenced() -> io::Error {
    io::Error::other(Fenced)
}
fn is_fenced(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|inner| inner.is::<Fenced>())
}
// The prompt is complete on the producer, but the snapshot did not arrive. The
// link or the receiver has a fault, so the next prompt must not try it at once.
#[derive(Debug)]
struct TransferFailed;
impl std::fmt::Display for TransferFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(TRANSFER_FAILED_MESSAGE)
    }
}
impl std::error::Error for TransferFailed {}
fn transfer_failed() -> io::Error {
    io::Error::other(TransferFailed)
}
fn is_transfer_failed(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|inner| inner.is::<TransferFailed>())
}

fn status_frame(key: &hmac::Key, nonce: &[u8], tag: &[u8], cursor: u32) -> [u8; 36] {
    let mut frame = [0; 36];
    frame[..4].copy_from_slice(&cursor.to_be_bytes());
    let digest = proof(key, b"status", nonce, &[tag, &frame[..4]].concat());
    frame[4..].copy_from_slice(&digest);
    frame
}

fn await_status(
    s: &mut TcpStream,
    key: &hmac::Key,
    nonce: &[u8],
    tag: &[u8],
    until: Instant,
    idle: Duration,
    gone: &mut dyn FnMut() -> bool,
) -> io::Result<()> {
    let mut last = 0;
    loop {
        let mut frame = [0; 36];
        let stall = Instant::now() + idle;
        if let Err(e) = receive(s, &mut frame, until.min(stall), gone) {
            // Sustained progress reached this prompt's budget, not a hung peer.
            if e.kind() == io::ErrorKind::TimedOut && until < stall && last > 0 {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "PD prompt budget exhausted"));
            }
            return Err(e);
        }
        if !verify(key, b"status", nonce, &[tag, &frame[..4]].concat(), &frame[4..]) {
            return Err(bad("PD invalid producer status"));
        }
        match u32::from_be_bytes(frame[..4].try_into().unwrap()) {
            READY => return Ok(()),
            FENCED => return Err(fenced()),
            TRANSFER_FAILED => return Err(transfer_failed()),
            REFUSED => return Err(io::Error::new(io::ErrorKind::WouldBlock, "PD preparation refused")),
            n if n > last && n <= 262144 => last = n,
            _ => return Err(bad("PD invalid producer progress")),
        }
    }
}

fn exchange(
    payload: &[u8],
    addr: SocketAddr,
    bind: std::net::Ipv4Addr,
    (key, transport): (&hmac::Key, Transport),
    handshake: Instant,
    budget: Execution,
    gone: &mut dyn FnMut() -> bool,
) -> io::Result<()> {
    let mut s = connect_bound(addr, bind, remaining(handshake, gone)?.min(HANDSHAKE))?;
    s.set_nodelay(true)?;
    let mut nonce = [0; 32];
    let challenge = random()?;
    send(&mut s, &challenge, handshake, gone)?;
    receive(&mut s, &mut nonce, handshake, gone)?;
    let mut server_proof = [0; 32];
    receive(&mut s, &mut server_proof, handshake, gone)?;
    if !verify(key, transport.label(), &nonce, &challenge, &server_proof) {
        if [Transport::Tcp, Transport::Usb]
            .iter()
            .any(|mode| verify(key, mode.label(), &nonce, &challenge, &server_proof))
        {
            return Err(bad("PD transport mismatch: check USB4 mode on both hosts"));
        }
        return Err(bad("PD producer authentication failed"));
    }
    send(&mut s, &proof(key, transport.consumer_label(), &nonce, &challenge), handshake, gone)?;
    let tag = proof(key, b"prepare", &nonce, payload);
    let upload = Instant::now() + UPLOAD;
    send(&mut s, &(payload.len() as u32).to_be_bytes(), upload, gone)?;
    send(&mut s, &tag, upload, gone)?;
    send(&mut s, payload, upload, gone)?;
    await_status(&mut s, key, &nonce, &tag, Instant::now() + budget.total, budget.idle, gone)
}

type History = VecDeque<(Option<Value>, Arc<[i64]>)>;
#[derive(Default)]
pub(crate) struct Router {
    config: Option<Config>,
    mtp: bool,
    mtp_rows: Option<usize>,
    // Hints only. An evicted prefix can always be recomputed by the local engine.
    recent: Mutex<History>,
    local_logs: Mutex<std::collections::HashMap<&'static str, Instant>>,
}
fn local_reason(r: &Request, mtp: bool, sampled: bool, prompt_rows: usize, mtp_rows: Option<usize>) -> Option<&'static str> {
    if r.constraint.is_some() {
        return Some("constraint");
    }
    if r.output_sampling.is_some() {
        return Some("output_sampling");
    }
    if r.tool_sampling.is_some() {
        return Some("tool_sampling");
    }
    if r.think_moe_top_k.is_some() {
        return Some("thinking_route");
    }
    if r.cache_control != "auto" {
        return Some("cache_policy");
    }
    if !r.images.is_empty() || r.ablate || r.loop_passes != 0 || !matches!(r.rope_mode.as_deref(), None | Some("plain"))
    {
        return Some("unsupported_prompt");
    }
    if r.spec != 0 {
        if !mtp {
            return Some("mtp_disabled");
        }
        if r.max_tokens <= 1 {
            return Some("short_draft");
        }
        if !(1..=7).contains(&r.spec)
            || r.draft_head != "64k"
            || !r.draft_q.is_finite()
            || r.draft_q <= 0.
            || r.draft_adapt == Some(1)
        {
            return Some("unsupported_draft");
        }
        if !mtp_warmup_fits(prompt_rows, r.mtp_prefix, mtp_rows) {
            return Some("mtp_window_exceeded");
        }
    }
    if !sampled
        && (r.temperature != 0. || r.frequency_penalty != 0. || r.presence_penalty != 0. || r.repetition_penalty != 1.)
    {
        return Some("sampled_disabled");
    }
    None
}

fn dispatch_local_reason(
    r: &Request,
    mtp: bool,
    sampled: bool,
    prompt_rows: usize,
    mtp_rows: Option<usize>,
    fields: &crucible_chat::Dict,
    is_continuation: bool,
) -> Option<&'static str> {
    if is_continuation {
        return Some("continuation");
    }
    local_reason(r, mtp, sampled, prompt_rows, mtp_rows)
        .or_else(|| (!sampled && fields.contains_key("thinking_dry")).then_some("sampled_disabled"))
}

#[cfg(test)]
fn eligible(r: &Request, mtp: bool, sampled: bool) -> bool {
    local_reason(r, mtp, sampled, 0, None).is_none()
}

// Keep the draft policy intact. BatchSession selects speculation only
// when max_tokens > 1, even though the producer never samples a token.
fn prepare_source(fields: &crucible_chat::Dict, ids: &[i64], spec: i64) -> (Payload, usize) {
    let mut source = fields.clone();
    let has_thinking_dry = fields.contains_key("thinking_dry");
    if has_thinking_dry {
        // DRY history is empty during prompt prefill; strip thinking-only fields from the producer.
        for key in ["thinking_dry", "in_thinking", "think_end_id"] {
            source.shift_remove(key);
        }
    }
    // A producer never owns the draw. Keep seed and penalty history solely
    // on the decoder, including when a stale hit retries through prepare_job.
    if has_thinking_dry
        || [("temperature", 0.), ("presence_penalty", 0.), ("frequency_penalty", 0.), ("repetition_penalty", 1.)]
            .iter()
            .any(|(name, neutral)| crate::pyval::as_f64(fields.get(*name)).is_some_and(|v| v != *neutral))
    {
        for key in [
            "seed",
            "top_k",
            "top_p",
            "min_p",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
            "penalty_prompt",
        ] {
            source.shift_remove(key);
        }
        source.insert("temperature".into(), Value::Float(0.));
        source.insert("pd_full_logits".into(), Value::Int(1));
    }
    source.insert("max_tokens".into(), Value::Int(if spec == 0 { 1 } else { 2 }));
    Payload::prepare(source, ids)
}

impl Router {
    pub(super) fn earlier_grant_fits(&self, fits: impl Fn(i64) -> bool) -> bool {
        self.config.as_ref().is_some_and(|cfg| lock(&cfg.admission.queue).grants.iter().any(|(_, need)| fits(*need)))
    }

    pub(super) fn control(&self) -> Option<Control> {
        lock(&self.config.as_ref()?.admission.queue).control.pop_front()
    }

    // The decoder engine can find its own lanes fenced before any producer
    // reports it. Record that before the waiting submitter wakes.
    pub(super) fn reservation_refused(&self, error: Option<&str>) {
        let Some(config) = &self.config else { return };
        if config.transport == Transport::Usb && error == Some(FENCED_MESSAGE) {
            config.admission.fence();
        }
    }

    pub(super) fn streams(&self) -> Option<[i32; 4]> {
        self.config.as_ref()?.streams
    }

    #[cfg(test)]
    pub(super) fn from_options(
        options: &mut Vec<String>,
        worker: &Arc<super::sync::Event>,
    ) -> io::Result<Option<Box<Self>>> {
        Self::from_options_for_model(options, worker, false)
    }

    pub(super) fn from_options_for_model(
        options: &mut Vec<String>,
        worker: &Arc<super::sync::Event>,
        nano: bool,
    ) -> io::Result<Option<Box<Self>>> {
        let Some(config) = parse_options(options, false)? else { return Ok(None) };
        config.admission.worker.get_or_init(|| worker.clone());
        let mtp = config.mtp;
        let mut router = Box::new(Self { config: Some(config), ..Self::default() });
        router.configure_mtp(mtp, options, nano);
        Ok(Some(router))
    }
    fn configure_mtp(&mut self, flag: bool, options: &[String], nano: bool) {
        self.mtp = flag && !options.iter().any(|s| {
            let flag = s.split_once('=').map_or(s.as_str(), |(name, _)| name);
            matches!(flag, "--dflash" | "--draft-blocks") || (!nano && flag == "--lora")
        });
        self.mtp_rows = router_mtp_rows(self.mtp, options);
    }

    pub(super) fn remember(&self, job: &SchedJob, tail: &[i64]) {
        if let Some(p) = &job.payload.prompt {
            let mut ids = Vec::with_capacity(p.len() as usize + tail.len());
            ids.extend_from_slice(p.ids());
            ids.extend_from_slice(tail);
            let ids: Arc<[i64]> = ids.into();
            let mut hints = lock(&self.recent);
            if hints.len() >= 32 {
                hints.pop_front();
            }
            hints.push_back((job.payload.fields.get("tenant").cloned(), ids));
        }
    }
    fn new_tokens(&self, ids: &[i64], tenant: Option<&Value>) -> usize {
        // Compare long prefixes outside the mutex shared with the decoder.
        let snapshot = lock(&self.recent).clone();
        ids.len()
            - snapshot
                .iter()
                .filter(|(t, _)| t.as_ref().and_then(Value::as_str) == tenant.and_then(Value::as_str))
                .map(|(_, p)| p.iter().zip(ids).take_while(|(a, b)| a == b).count())
                .max()
                .unwrap_or(0)
    }
    // At most one diagnostic per fixed reason per minute. No tenant or prompt data.
    fn report_local(&self, reason: &'static str) {
        let now = Instant::now();
        let mut logs = lock(&self.local_logs);
        if logs.get(reason).is_some_and(|next| now < *next) {
            return;
        }
        logs.insert(reason, now + Duration::from_secs(60));
        drop(logs);
        eprintln!("pd_route local reason={reason}");
    }
    pub(super) fn dispatch(
        &self,
        job: &mut Arc<SchedJob>,
        ids: &[i64],
        r: &Request,
        opts: &SubmitOptions,
        gone: &mut dyn FnMut() -> bool,
    ) -> SchedResult<()> {
        let Some(config) = &self.config else { return Ok(()) };
        if config.admission.fenced.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(());
        }
        let reason = dispatch_local_reason(
            r,
            self.mtp,
            config.sampled,
            ids.len(),
            self.mtp_rows,
            &job.payload.fields,
            opts.after.is_some(),
        );
        if let Some(reason) = reason {
            self.report_local(reason);
            return Ok(());
        }
        if r.spec > 0 && !matches!(job.payload.fields.get("max_tokens"),Some(Value::Int(n)) if *n>1) {
            self.report_local("short_draft");
            return Ok(());
        }
        let new = self.new_tokens(ids, job.payload.fields.get("tenant"));
        let threshold = config.threshold;
        let limit = config.limit;
        if new < threshold || ids.len() > limit {
            self.report_local(if ids.len() > limit { "above_limit" } else { "below_threshold" });
            // Only a provisional cache hit can be reconsidered after admission.
            // Short, ineligible and already attempted jobs keep the zero sentinel.
            if (threshold..=limit).contains(&ids.len()) && job.payload.prompt.is_some() {
                job.pd_threshold.store(threshold, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok(());
        }
        if let Some(prepared) = config.prepare_job(job, ids, r.spec, new, gone)? {
            Arc::get_mut(job).ok_or_else(invalid)?.payload = prepared;
        }
        Ok(())
    }

    // Called by the decoder worker only after it consumes the one-shot hint.
    // Do not serialize a prompt or wait for a producer on the worker.
    pub(super) fn prepare_miss(&self, job: &Arc<SchedJob>, cached: usize) -> Option<Miss> {
        let config = self.config.as_ref()?;
        if config.admission.fenced.load(std::sync::atomic::Ordering::Acquire) {
            return None;
        }
        let rows = job.payload.prompt.as_ref()?.ids().len();
        let new = rows.checked_sub(cached)?;
        if new < config.threshold || rows > config.limit || job.payload.fields.contains_key("pd_ticket") {
            return None;
        }
        let Value::Int(spec) = job.payload.fields.get("spec")? else { return None };
        if *spec > 0 {
            let Value::Int(mtp_prefix) = job.payload.fields.get("mtp_prefix")? else { return None };
            if !mtp_warmup_fits(rows, *mtp_prefix, self.mtp_rows) {
                return None;
            }
        }
        Some(Miss { config: config.clone(), job: job.clone(), spec: *spec, new })
    }
}

pub(super) struct Miss {
    config: Config,
    job: Arc<SchedJob>,
    spec: i64,
    new: usize,
}

impl Miss {
    pub(super) fn run(self, gone: &mut dyn FnMut() -> bool) -> SchedResult<Option<Payload>> {
        let payload = &self.job.payload;
        let ids = payload.prompt.as_ref().ok_or_else(invalid)?.ids();
        eprintln!("pd_route stale rows={} new={}", ids.len(), self.new);
        self.config.prepare_job(&self.job, ids, self.spec, self.new, gone)
    }
}

impl Config {
    fn prepare_job(
        &self,
        job: &SchedJob,
        ids: &[i64],
        spec: i64,
        new: usize,
        gone: &mut dyn FnMut() -> bool,
    ) -> SchedResult<Option<Payload>> {
        if gone() {
            return Err(io::Error::from(io::ErrorKind::BrokenPipe).into());
        }
        let start = Instant::now();
        // Keep the original job intact until the producer acknowledges verified staging.
        let mut fields = job.payload.fields.clone();
        let mut lease = None;
        let prepared = random().and_then(|nonce| {
            let ticket = nonce.iter().map(|v| format!("{v:02x}")).collect::<String>();
            fields.insert("pd_ticket".into(), Value::str(&ticket));
            let (p, len) = prepare_source(&fields, ids, spec);
            if len > MAX - 256 {
                return Err(invalid());
            }
            let line = p.prompt.as_ref().ok_or_else(invalid)?.line();
            let until = start + QUEUE_WAIT;
            submit_reserved(line.as_bytes(), self, until, Execution::for_rows(ids.len()), gone, |gone| {
                let mut credit = Lease::new(&self.admission, ticket);
                credit.wait(ids.len(), spec > 0, job.max_tokens(), until, gone)?;
                lease = Some(credit);
                Ok(())
            })
        });
        if !use_remote(prepared, gone)? {
            return Ok(None);
        }
        lease.ok_or_else(invalid)?.attach(job, gone)?;
        fields.insert("cache_control".into(), Value::str("refresh"));
        eprintln!(
            "pd_route remote rows={} new={new} elapsed_ms={:.3} spec={spec}",
            ids.len(),
            start.elapsed().as_secs_f64() * 1e3,
        );
        Ok(Some(Payload::prepare(fields, ids).0))
    }
}

fn use_remote(result: io::Result<()>, gone: &mut dyn FnMut() -> bool) -> SchedResult<bool> {
    if gone() {
        return Err(io::Error::from(io::ErrorKind::BrokenPipe).into());
    }
    if let Err(err) = result {
        if !is_fenced(&err) {
            eprintln!("pd_route local after remote preparation failed: {err}");
        }
        return Ok(false);
    }
    Ok(true)
}

// An engine protocol violation makes slot ownership uncertain. Drop the
// connection and reap the worker instead of trying to parse the next request.
fn broken() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "PD engine protocol failure")
}
fn fatal(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::InvalidData
}
fn event(reader: &mut impl BufRead) -> io::Result<Value> {
    let mut line = String::new();
    reader.take(MAX as u64).read_line(&mut line).map_err(|_| broken())?;
    if !line.ends_with('\n') {
        return Err(broken());
    }
    pyjson::loads(&line).map_err(|_| broken())
}
#[derive(Debug)]
enum Reply {
    Complete,
    Cursor(usize),
    // FailRequest removed this ID before emitting its request-scoped error.
    Released,
    // As Released, and the error is a snapshot that did not arrive.
    TransferFailed,
}
fn command(input: &mut impl Write, output: &mut impl BufRead, op: &str, line: &str) -> io::Result<Reply> {
    writeln!(input, "{line}").and_then(|()| input.flush()).map_err(|_| broken())?;
    let mut failed = false;
    let mut group_fenced = false;
    let mut transfer_failed = false;
    let mut released = false;
    let mut opened = false;
    loop {
        let response = event(output)?;
        match response.get("event").and_then(Value::as_str) {
            Some("batch_end") => {
                if response.get("op").and_then(Value::as_str) != Some(op) {
                    return Err(broken());
                }
                if group_fenced {
                    return Err(fenced());
                }
                if released {
                    return Ok(if transfer_failed { Reply::TransferFailed } else { Reply::Released });
                }
                if failed {
                    return Err(if op == "close" { broken() } else { invalid() });
                }
                if op == "open" && !opened {
                    return Err(broken());
                }
                if op == "prefill" {
                    return match response.get("cursor") {
                        Some(Value::Int(i)) if *i > 0 => Ok(Reply::Cursor(*i as usize)),
                        _ => Err(broken()),
                    };
                }
                return Ok(Reply::Complete);
            }
            Some("opened")
                if op == "open" && !failed && !opened && matches!(response.get("request_id"), Some(Value::Int(1))) =>
            {
                opened = true
            }
            Some("error") if !opened && !failed => {
                failed = true;
                let text = response.get("error").and_then(Value::as_str);
                transfer_failed = text == Some(TRANSFER_FAILED_MESSAGE);
                group_fenced = text == Some(FENCED_MESSAGE)
                    && (op == "open" || (op == "prefill" && response.get("request_id").is_some()));
                if let Some(id) = response.get("request_id") {
                    if op != "prefill"
                        || !matches!(id, Value::Int(1))
                        || !matches!(response.get("recoverable"), Some(Value::Bool(true)))
                    {
                        return Err(broken());
                    }
                    released = true;
                }
            }
            _ => return Err(broken()),
        }
    }
}
fn validate_payload(payload: &str, mtp: bool, mtp_rows: Option<usize>) -> io::Result<usize> {
    let parsed = pyjson::loads(payload).map_err(|_| invalid())?;
    let ids = parsed.get("ids").and_then(Value::as_list).ok_or_else(invalid)?;
    let ticket = parsed.get("pd_ticket").and_then(Value::as_str).ok_or_else(invalid)?;
    if ids.is_empty()
        || ids.len() > 1_048_576
        || !ids.iter().all(|id| matches!(id, Value::Int(0..=248319)))
        || ticket.len() != 64
        || !ticket.bytes().all(|c| c.is_ascii_hexdigit())
        || !match (parsed.get("spec"), parsed.get("max_tokens")) {
            (Some(Value::Int(0)), Some(Value::Int(1))) => true,
            (Some(Value::Int(1..=7)), Some(Value::Int(2))) => {
                mtp && parsed.get("draft_head").and_then(Value::as_str) == Some("64k")
                    && matches!(parsed.get("draft_adapt"), Some(Value::Int(0)))
                    && matches!(parsed.get("mtp_prefix"), Some(Value::Int(w)) if mtp_warmup_fits(ids.len(), *w, mtp_rows))
                    && matches!(parsed.get("draft_q"),Some(Value::Float(q)) if *q>0. && *q<=1.)
            }
            _ => false,
        }
        || parsed.get("cache_control").and_then(Value::as_str) != Some("auto")
    {
        return Err(invalid());
    }
    Ok(ids.len())
}

#[cfg(test)]
fn prepare(
    s: &mut TcpStream,
    key: &hmac::Key,
    mtp: bool,
    limit: usize,
    input: &mut impl Write,
    output: &mut impl BufRead,
) -> io::Result<()> {
    prepare_mode(s, key, mtp, limit, input, output, Transport::Tcp)
}

#[cfg(test)]
fn prepare_mode(
    s: &mut TcpStream,
    key: &hmac::Key,
    mtp: bool,
    limit: usize,
    input: &mut impl Write,
    output: &mut impl BufRead,
    transport: Transport,
) -> io::Result<()> {
    prepare_mode_with_mtp(s, (key, transport), (mtp, None), limit, input, output)
}

#[cfg(test)]
fn prepare_mode_with_mtp(
    s: &mut TcpStream,
    link: (&hmac::Key, Transport),
    mtp: (bool, Option<usize>),
    limit: usize,
    input: &mut impl Write,
    output: &mut impl BufRead,
) -> io::Result<()> {
    let nonce = control_link::authenticate(s, link, || false)?;
    prepare_authenticated(s, &nonce, link, mtp, limit, input, output)
}

fn prepare_authenticated(
    s: &mut TcpStream,
    nonce: &[u8; 32],
    (key, transport): (&hmac::Key, Transport),
    (mtp, mtp_rows): (bool, Option<usize>),
    limit: usize,
    input: &mut impl Write,
    output: &mut impl BufRead,
) -> io::Result<()> {
    let start = Instant::now();
    let upload = start + UPLOAD;
    let mut size = [0; 4];
    receive(s, &mut size, upload, &mut || false)?;
    let n = u32::from_be_bytes(size) as usize;
    if n == 0 || n > MAX - 256 {
        return Err(bad("PD invalid message length"));
    }
    let mut tag = [0; 32];
    let mut bytes = vec![0; n];
    receive(s, &mut tag, upload, &mut || false)?;
    receive(s, &mut bytes, upload, &mut || false)?;
    if !verify(key, b"prepare", nonce, &bytes, &tag) {
        return Err(bad("PD invalid preparation signature"));
    }
    let prepared: io::Result<()> = (|| {
        let payload = std::str::from_utf8(&bytes).map_err(|_| invalid())?;
        if payload.contains(['\r', '\n']) {
            return Err(invalid());
        }
        let rows = validate_payload(payload, mtp, mtp_rows)?;
        if rows > limit {
            return Err(bad("PD request exceeds max-rows"));
        }
        command(input, output, "open", &format!(r#"{{"op":"open","request_id":1,"request":{payload}}}"#))?;
        let mut released = false;
        let result = (|| {
            let mut cursor = 0;
            while cursor < rows {
                s.set_nonblocking(true)?;
                let disconnected = !matches!(s.peek(&mut [0]),Err(e) if e.kind()==io::ErrorKind::WouldBlock);
                s.set_nonblocking(false)?;
                if disconnected {
                    return Err(invalid());
                }
                let next = match command(input, output, "prefill", r#"{"op":"prefill","request_id":1}"#)? {
                    Reply::Cursor(n) => n,
                    Reply::Released => {
                        released = true;
                        return Err(invalid());
                    }
                    Reply::TransferFailed => {
                        released = true;
                        return Err(transfer_failed());
                    }
                    Reply::Complete => return Err(broken()),
                };
                if next <= cursor || next > rows {
                    return Err(broken());
                }
                cursor = next;
                if cursor < rows {
                    send(s, &status_frame(key, nonce, &tag, cursor as u32), Instant::now() + HANDSHAKE, &mut || false)?;
                }
            }
            Ok(())
        })();
        if released || result.as_ref().is_err_and(|e| fatal(e) || is_fenced(e)) {
            return result;
        }
        command(input, output, "close", r#"{"op":"close","request_id":1}"#)?;
        result?;
        eprintln!("pd_producer rows={rows} elapsed_ms={:.3}", start.elapsed().as_secs_f64() * 1e3);
        Ok(())
    })();
    if let Err(error) = prepared {
        if !fatal(&error) {
            // A refused commit leaves the lanes open and empty. The engine then reports a failed transfer and no fence,
            // so the decoder keeps remote prefill on. The receiver refuses a commit only after the submitter left, so
            // nobody waits for this status and no cooldown starts.
            let status = match &error {
                e if transport == Transport::Usb && is_fenced(e) => FENCED,
                e if is_transfer_failed(e) => TRANSFER_FAILED,
                _ => REFUSED,
            };
            let _ = send(s, &status_frame(key, nonce, &tag, status), Instant::now() + HANDSHAKE, &mut || false);
        }
        return Err(error);
    }
    send(s, &status_frame(key, nonce, &tag, READY), Instant::now() + HANDSHAKE, &mut || false)
}

// A socket pair gives *both* directions a deadline, including a blocked write
// when the engine stops reading a long prompt. Reset only for a new transaction.
// The timeout is checked on every refill, so a trickle cannot extend it.
struct EngineIo {
    stream: UnixStream,
    until: Instant,
}
impl EngineIo {
    fn remaining(&self) -> io::Result<Duration> {
        self.until.checked_duration_since(Instant::now()).filter(|t| !t.is_zero()).ok_or_else(broken)
    }
}
impl Read for EngineIo {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.stream.set_read_timeout(Some(self.remaining()?))?;
        self.stream.read(bytes)
    }
}
impl Write for EngineIo {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.stream.set_write_timeout(Some(self.remaining()?))?;
        self.stream.write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

// Only this process owns the child handle. Always reap it on shutdown, even
// when the ready line or the first command fails.
struct Engine(Child);
impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn spawn_engine(cmd: &mut Command, timeout: Duration) -> io::Result<(Engine, EngineIo, BufReader<EngineIo>)> {
    let (parent, child) = UnixStream::pair()?;
    let until = Instant::now() + timeout;
    let input = EngineIo { stream: parent.try_clone()?, until };
    let output = BufReader::new(EngineIo { stream: parent, until });
    let process =
        cmd.stdin(Stdio::from(OwnedFd::from(child.try_clone()?))).stdout(Stdio::from(OwnedFd::from(child))).spawn()?;
    // Command retains its configured descriptors until dropped or replaced.
    cmd.stdin(Stdio::null()).stdout(Stdio::null());
    Ok((Engine(process), input, output))
}
fn next_peer(listener: &TcpListener, child: &mut Engine) -> io::Result<(TcpStream, SocketAddr)> {
    let mut next_warning = Instant::now();
    loop {
        if child.0.try_wait()?.is_some() {
            return Err(broken());
        }
        let mut p = libc::pollfd { fd: listener.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        // SAFETY: listener is borrowed for this call and p is one writable pollfd.
        let n = unsafe { libc::poll(&mut p, 1, 1000) };
        if n == 0 {
            continue;
        }
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        match listener.accept() {
            Ok(pair) => return Ok(pair),
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted) => continue,
            Err(e) => {
                // Linux may surface pending network errors or transient resource
                // pressure through accept. A bad listener itself is unrecoverable.
                if matches!(e.raw_os_error(), Some(libc::EBADF | libc::EINVAL | libc::ENOTSOCK)) {
                    return Err(e);
                }
                let now = Instant::now();
                if now >= next_warning {
                    eprintln!("pd_producer accept failed: {e}");
                    next_warning = now + Duration::from_secs(5);
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}
fn serve_request(
    stream: &mut TcpStream,
    nonce: &[u8; 32],
    config: &Config,
    input: &mut EngineIo,
    output: &mut BufReader<EngineIo>,
) -> io::Result<()> {
    input.until = Instant::now() + engine_budget(config.limit);
    output.get_mut().until = input.until;
    prepare_authenticated(
        stream,
        nonce,
        (&config.key, config.transport),
        (config.mtp, config.mtp_rows),
        config.limit,
        input,
        output,
    )
}

/// One engine owner, no per-request processes or temporary files.
pub fn producer(args: Vec<std::ffi::OsString>) -> io::Result<()> {
    let mut args = args
        .into_iter()
        .map(|s| s.into_string().map_err(|_| bad("invalid UTF-8 in pd-prefill arguments")))
        .collect::<io::Result<Vec<_>>>()?;
    let mut config = parse_options(&mut args, true)?.ok_or_else(invalid)?;
    let addr = config.addr;
    let listener = TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let mut cmd = Command::new(args.first().ok_or_else(invalid)?);
    inherit_streams(&mut cmd, config.streams);
    let (mut child, mut input, mut output) = spawn_engine(cmd.args(&args[1..]), Duration::from_secs(300))?;
    let ready =
        event(&mut output).map_err(|_| bad("PD producer engine failed to report readiness within 300 seconds"))?;
    let m = ready.get("model").ok_or_else(|| bad("PD producer engine did not report model metadata"))?;
    let number = |name: &str| super::lines::int_of(m.get(name)).unwrap_or(0);
    if ready.get("event").and_then(Value::as_str) != Some("ready")
        || ready.get("protocol").and_then(Value::as_str) != Some("batch-v1")
        || !supports_model(
            m.get("arch").and_then(Value::as_str).unwrap_or(""),
            number("vocab"),
            number("layers"),
            number("hidden"),
        )
    {
        return Err(bad("PD producer requires batch-v1 and a supported Qwen model"));
    }
    let ready_ctx = super::lines::int_of(ready.get("context")).filter(|&n| n > 0).map(|n| n as usize);
    let default_window = crate::request::default_mtp_window(number("layers") == 40) as usize;
    config.mtp_rows = producer_mtp_rows(ready_ctx, &args[1..], default_window);
    eprintln!("pd_producer ready {addr}");
    let mut gate = ControlGate::default();
    loop {
        let (mut stream, peer) = next_peer(&listener, &mut child)?;
        let Some(nonce) = gate.admit(&listener, (&mut stream, peer), &config) else { continue };
        if let Err(e) = serve_request(&mut stream, &nonce, &config, &mut input, &mut output) {
            eprintln!("pd_producer error: {e}");
            if fatal(&e) {
                return Err(e);
            }
        }
    }
}

// The HTTP test uses the real signed prepare protocol with a CPU engine transcript.
#[cfg(test)]
pub(crate) fn serve_test_prompt(stream: &mut TcpStream, rows: usize) -> Value {
    let key = control_key(&[42; 32], &"a".repeat(64)).unwrap();
    let events = format!(
        r#"{{"event":"opened","request_id":1}}
{{"event":"batch_end","op":"open"}}
{{"event":"batch_end","op":"prefill","cursor":{rows}}}
{{"event":"batch_end","op":"close"}}
"#
    );
    let mut commands = Vec::new();
    prepare(stream, &key, true, 8192, &mut commands, &mut events.as_bytes()).unwrap();
    let text = String::from_utf8(commands).unwrap();
    let opened = pyjson::loads(text.lines().next().unwrap()).unwrap();
    opened.get("request").unwrap().clone()
}

#[cfg(test)]
mod resume_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn loopback_producer(peer: &str, reset: bool, silent: usize) {
        use std::fs;
        let root = std::env::temp_dir().join(format!("pd-loop-{}-{reset}-{silent}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let key = root.join("key");
        fs::write(&key, [1; 32]).unwrap();
        std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        let doc = include_str!("../../../../docs/PREFILL_DECODE.md");
        let sample = doc.split_once("```json\n").unwrap().1.split_once("\n```").unwrap().0;
        let Value::Dict(mut fields) = pyjson::loads(sample).unwrap() else { panic!("invalid PD example") };
        fields.insert("control".into(), Value::str(addr.to_string()));
        fields.insert("peer".into(), Value::str(peer));
        fields.insert("key-file".into(), Value::str(key.to_str().unwrap()));
        // Keep the two test ports disjoint even if the OS picked a documented data port.
        if matches!(addr.port(), 35420 | 35421) {
            fields.insert("port".into(), Value::Int(35422));
        }
        fs::write(root.join("config"), pyjson::dumps(&Value::Dict(fields.clone()))).unwrap();
        fields.insert("role".into(), Value::str("recv"));
        let bind = fields.insert("bind".into(), Value::str(peer)).unwrap();
        fields.insert("peer".into(), bind);
        let (config, _) = parse_config(&pyjson::dumps(&Value::Dict(fields)), false).unwrap();
        let script = r#"
cd "$1" || exit 1
touch start
while [ ! -e proceed ]; do sleep 0.01; done
echo '{"event":"ready","model":{"arch":"qwen4_moe","vocab":248320,"layers":40,"hidden":2048},"protocol":"batch-v1"}'
read -r line || exit 1
echo '{"event":"opened","request_id":1}'
echo '{"event":"batch_end","op":"open"}'
read -r line || exit 1
echo '{"event":"batch_end","op":"prefill","cursor":3}'
read -r line || exit 1
echo '{"event":"batch_end","op":"close"}'
"#;
        let args = vec![
            "sh".into(),
            "-c".into(),
            script.into(),
            "sh".into(),
            root.clone().into_os_string(),
            "--pd-config".into(),
            root.join("config").into_os_string(),
        ];
        drop(probe);
        let server = std::thread::spawn(move || producer(args));
        let start = Instant::now();
        while !root.join("start").exists() {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(5));
        }
        if reset {
            let queued = TcpStream::connect(addr).unwrap();
            let linger = libc::linger { l_onoff: 1, l_linger: 0 };
            // SAFETY: the live stream and correctly sized linger value span the call.
            assert_eq!(
                unsafe {
                    libc::setsockopt(
                        queued.as_raw_fd(),
                        libc::SOL_SOCKET,
                        libc::SO_LINGER,
                        std::ptr::from_ref(&linger).cast(),
                        std::mem::size_of_val(&linger) as _,
                    )
                },
                0
            );
            drop(queued);
            std::thread::sleep(Duration::from_millis(30));
        }
        fs::write(root.join("proceed"), b"").unwrap();
        if !reset {
            // A connection on the wrong rail must not reach the challenge exchange.
            let mut other = TcpStream::connect(addr).unwrap();
            other.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let _ = other.write_all(&[1; 32]);
            match other.read(&mut [0; 1]) {
                Ok(0) => {}
                Err(e) if e.kind() == io::ErrorKind::ConnectionReset => {}
                result => panic!("unexpected wrong-rail reply: {result:?}"),
            }
        }
        // Connections from the address of the consumer that send nothing wait in front of the real one.
        let silent: Vec<_> = (0..silent).map(|_| connect_bound(addr, config.bind, HANDSHAKE).unwrap()).collect();
        let result = remote(VALID, &config, &mut || start.elapsed() > Duration::from_secs(6));
        drop(silent);
        fs::remove_dir_all(&root).unwrap();
        result.unwrap();
        assert!(server.join().unwrap().is_err()); // fake engine exits after one transaction
    }

    #[test]
    fn producer_accepts_documented_loopback_source() {
        loopback_producer("127.0.0.3,127.0.0.4", false, 0);
    }

    #[test]
    fn producer_serves_the_consumer_behind_silent_connections() {
        loopback_producer("127.0.0.3,127.0.0.4", false, 5);
    }

    #[test]
    fn producer_survives_reset_queued_before_ready() {
        loopback_producer("127.0.0.1,127.0.0.4", true, 0);
    }

    #[test]
    fn config_and_key_read_errors_identify_the_setting() {
        let mut args = vec!["--pd-config".to_owned(), "/dev/null/missing".to_owned()];
        assert!(parse_options(&mut args, true).err().unwrap().to_string().contains("--pd-config"));
        let doc = include_str!("../../../../docs/PREFILL_DECODE.md");
        let sample = doc.split_once("```json\n").unwrap().1.split_once("\n```").unwrap().0;
        assert!(parse_config(&sample.replace("/run/secrets/prefill.key", "/dev/null/missing"), true)
            .err()
            .unwrap()
            .to_string()
            .contains("key-file"));
    }

    #[test]
    fn usb4_transport_is_authenticated_before_engine_open() {
        for (producer_mode, consumer_mode) in [(Transport::Tcp, Transport::Usb), (Transport::Usb, Transport::Tcp)] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut cfg = loopback_config(&listener);
            cfg.transport = consumer_mode;
            let key = cfg.key.clone();
            let producer = std::thread::spawn(move || {
                let mut engine = Vec::new();
                let mut stream = listener.accept().unwrap().0;
                assert!(
                    prepare_mode(&mut stream, &key, false, 6, &mut engine, &mut io::empty(), producer_mode).is_err()
                );
                assert!(engine.is_empty());
            });
            let error = remote(VALID, &cfg, &mut || false).unwrap_err();
            assert!(error.to_string().contains("transport mismatch"), "{error}");
            producer.join().unwrap();
        }
    }

    #[test]
    fn usb4_signed_fence_disables_future_remote_offers() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut cfg = loopback_config(&listener);
        cfg.transport = Transport::Usb;
        let key = cfg.key.clone();
        let producer = std::thread::spawn(move || {
            let mut engine = Vec::new();
            let mut stream = listener.accept().unwrap().0;
            let mut events = br#"{"event":"error","recoverable":true,"error":"USB4 group fenced"}
{"event":"batch_end","op":"open"}
"#
            .as_slice();
            assert!(prepare_mode(&mut stream, &key, false, 6, &mut engine, &mut events, Transport::Usb).is_err());
            assert!(!String::from_utf8(engine).unwrap().contains("prefill"));
            listener
        });
        assert!(remote(VALID, &cfg, &mut || false).is_err());
        let server = producer.join().unwrap();
        assert!(cfg.admission.fenced.load(std::sync::atomic::Ordering::Acquire));
        lock(&cfg.admission.queue).retry_after = None;
        let router = Router { config: Some(cfg.clone()), ..Default::default() };
        let ids = [1, 2, 3];
        let (payload, _) = Payload::prepare(crate::dict! {"spec"=>0,"cache_control"=>"auto","max_tokens"=>8}, &ids);
        let mut job = SchedJob::with_prompt(super::super::job::JobParts::new(payload.fields, 0.), payload.prompt);
        router.remember(&job, &[]);
        let request = Request::new("chat", "pd", 8, 0);
        router.dispatch(&mut job, &ids, &request, &SubmitOptions::default(), &mut || false).unwrap();
        assert_eq!(job.pd_threshold.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert!(router.prepare_miss(&job, 0).is_none());
        let denied =
            submit_reserved(VALID, &cfg, Instant::now() + HANDSHAKE, Execution::for_rows(3), &mut || false, |_| {
                panic!("fenced waiter requested credits")
            })
            .unwrap_err();
        assert!(is_fenced(&denied));
        server.set_nonblocking(true).unwrap();
        assert_eq!(server.accept().unwrap_err().kind(), io::ErrorKind::WouldBlock);
    }

    #[test]
    fn usb4_transfer_fence_releases_credit_once_and_keeps_decoder_sampling() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut cfg = loopback_config(&listener);
        cfg.transport = Transport::Usb;
        cfg.sampled = true;
        let key = cfg.key.clone();
        let router = Router { config: Some(cfg.clone()), ..Default::default() };
        let producer = std::thread::spawn(move || {
            let mut commands = Vec::new();
            let mut stream = listener.accept().unwrap().0;
            let mut events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"error","request_id":1,"recoverable":true,"error":"USB4 group fenced"}
{"event":"batch_end","op":"prefill"}
"#
            .as_slice();
            let error =
                prepare_mode(&mut stream, &key, false, 6, &mut commands, &mut events, Transport::Usb).unwrap_err();
            assert!(is_fenced(&error) && !fatal(&error));
            let commands = String::from_utf8(commands).unwrap();
            assert_eq!(commands.lines().count(), 2, "a released transfer must not close twice");
            let open = pyjson::loads(commands.lines().next().unwrap()).unwrap();
            let source = open.get("request").unwrap();
            assert!(matches!(source.get("pd_full_logits"), Some(Value::Int(1))));
            assert!(source.get("seed").is_none());
        });
        let ids = [1, 2, 3];
        let fields = crate::dict! {"spec"=>0,"cache_control"=>"auto","max_tokens"=>8,"temperature"=>0.7,"seed"=>42};
        let (payload, _) = Payload::prepare(fields, &ids);
        let job = SchedJob::with_prompt(super::super::job::JobParts::new(payload.fields, 0.), payload.prompt);
        let until = Instant::now() + Duration::from_secs(5);
        let grant = std::thread::scope(|scope| {
            let worker = scope.spawn(|| loop {
                if let Some(Control::Reserve { ticket, reply, .. }) = router.control() {
                    reply.send(Some(true)).unwrap();
                    break ticket;
                }
                assert!(Instant::now() < until);
                std::thread::sleep(Duration::from_millis(2));
            });
            assert!(cfg.prepare_job(&job, &ids, 0, 3, &mut || Instant::now() >= until).unwrap().is_none());
            worker.join().unwrap()
        });
        producer.join().unwrap();
        assert!(cfg.admission.fenced.load(std::sync::atomic::Ordering::Acquire));
        assert!(matches!(router.control(), Some(Control::Cancel(ticket)) if ticket == grant));
        assert!(router.control().is_none() && lock(&cfg.admission.queue).grants.is_empty());
        assert!(lock(&job.pd_lease).is_none());
        assert!(matches!(job.payload.fields.get("seed"), Some(Value::Int(42))));
        assert_eq!(crate::pyval::as_f64(job.payload.fields.get("temperature")), Some(0.7));
        assert!(!job.payload.fields.contains_key("pd_ticket"));
    }

    // The commit refusal of the receiver reaches this side as a failed transfer. The client that left caused it, so it
    // costs only that request. With a client that still waits, the transfer has a fault, and the cooldown starts. No
    // case fences the route.
    #[test]
    fn usb4_failed_transfer_keeps_remote_prefill() {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Commands(Arc<AtomicBool>);
        impl Write for Commands {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if String::from_utf8_lossy(bytes).contains("prefill") {
                    self.0.store(true, Ordering::Release);
                }
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        for client_leaves in [false, true] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut cfg = loopback_config(&listener);
            cfg.transport = Transport::Usb;
            let key = cfg.key.clone();
            let router = Router { config: Some(cfg.clone()), ..Default::default() };
            let started = Arc::new(AtomicBool::new(false));
            let mut commands = Commands(started.clone());
            let producer = std::thread::spawn(move || {
                let mut events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"error","request_id":1,"recoverable":true,"error":"PD transfer failed"}
{"event":"batch_end","op":"prefill"}
{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"prefill","cursor":3}
{"event":"batch_end","op":"close"}
"#
                .as_slice();
                let mut serve = || {
                    let mut stream = listener.accept().unwrap().0;
                    prepare_mode(&mut stream, &key, false, 6, &mut commands, &mut events, Transport::Usb)
                };
                let refused = serve().unwrap_err();
                assert!(!is_fenced(&refused) && !fatal(&refused), "{refused}");
                serve().unwrap();
            });
            let ids = [1, 2, 3];
            let new_job = || {
                let fields = crate::dict! {"spec"=>0,"cache_control"=>"auto","max_tokens"=>8};
                let (payload, _) = Payload::prepare(fields, &ids);
                SchedJob::with_prompt(super::super::job::JobParts::new(payload.fields, 0.), payload.prompt)
            };
            let until = Instant::now() + Duration::from_secs(5);
            let attempt = |job: &SchedJob, gone: &mut dyn FnMut() -> bool| {
                std::thread::scope(|scope| {
                    let worker = scope.spawn(|| loop {
                        if let Some(Control::Reserve { ticket, reply, .. }) = router.control() {
                            reply.send(Some(true)).unwrap();
                            break ticket;
                        }
                        assert!(Instant::now() < until);
                        std::thread::sleep(Duration::from_millis(2));
                    });
                    let prepared = cfg.prepare_job(job, &ids, 0, 3, gone);
                    (prepared, worker.join().unwrap())
                })
            };
            let job = new_job();
            let (prepared, grant) = attempt(&job, &mut || client_leaves && started.load(Ordering::Acquire));
            if client_leaves {
                assert!(prepared.is_err(), "a client that left gets no local prefill");
            } else {
                assert!(prepared.unwrap().is_none(), "a refused transfer uses local prefill");
            }
            assert!(matches!(router.control(), Some(Control::Cancel(ticket)) if ticket == grant));
            assert!(router.control().is_none() && lock(&job.pd_lease).is_none());
            assert!(!cfg.admission.fenced.load(Ordering::Acquire), "a refusal is not a fence");
            {
                let mut queue = lock(&cfg.admission.queue);
                assert!(queue.grants.is_empty() && queue.tickets.is_empty());
                assert_eq!(queue.retry_after.take().is_some(), !client_leaves);
            }
            let next = new_job();
            let (prepared, grant) = attempt(&next, &mut || false);
            let ticket = prepared.unwrap().expect("the next request uses remote prefill").fields.get("pd_ticket").cloned();
            assert_eq!(ticket.as_ref().and_then(Value::as_str), Some(grant.as_str()));
            assert!(lock(&next.pd_lease).is_some() && !cfg.admission.fenced.load(Ordering::Acquire));
            producer.join().unwrap();
        }
    }

    #[test]
    fn usb4_both_roles_pass_only_the_validated_descriptors_to_the_direct_engine() {
        use crate::sched::batch_backend::BatchedEngineBackend;
        use crate::sched::testkit::{fake_options, Scratch};
        use std::os::unix::fs::PermissionsExt;
        let scratch = Scratch::new();
        let key = scratch.file("key");
        std::fs::write(&key, [7; 32]).unwrap();
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
        let pairs: Vec<_> = (0..4).map(|_| UnixStream::pair().unwrap()).collect();
        let fds: [i32; 4] = std::array::from_fn(|i| pairs[i].0.as_raw_fd());
        for (s, _) in &pairs {
            s.set_nonblocking(true).unwrap();
        }
        let exe = scratch.file("engine");
        std::fs::write(
            &exe,
            r#"#!/usr/bin/env python3
import os,sys
fds=list(map(int,sys.argv[sys.argv.index("--pd-usb4-fds")+1].split(",")))
assert len(fds)==4
for fd in fds: os.fstat(fd)
open(sys.argv[0]+".received","w").write(str(fds))
"#,
        )
        .unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o700)).unwrap();
        let path = scratch.file("config");
        let doc = include_str!("../../../../docs/PREFILL_DECODE.md");
        let sample = doc.split_once("```json\n").unwrap().1.split_once("\n```").unwrap().0;
        let mut fields = super::super::testkit::d(sample);
        let socket = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = socket.local_addr().unwrap();
        drop(socket);
        fields.insert("control".into(), Value::str(addr.to_string()));
        fields.insert("port".into(), Value::Int(12345));
        fields.insert("key-file".into(), Value::str(key));
        fields.insert(
            "transport".into(),
            pyjson::loads(&format!(r#"{{"kind":"usb4stream-v1","fds":{fds:?}}}"#)).unwrap(),
        );
        for role in ["send", "recv"] {
            fields.insert("role".into(), Value::str(role));
            if role == "recv" {
                let bind = fields.insert("bind".into(), Value::str("127.0.0.3,127.0.0.4")).unwrap();
                fields.insert("peer".into(), bind);
            }
            let text = pyjson::dumps(&Value::Dict(fields.clone()));
            std::fs::write(&path, &text).unwrap();
            let mut closed = fields.clone();
            closed.insert(
                "transport".into(),
                pyjson::loads(r#"{"kind":"usb4stream-v1","fds":[2147483647,8,9,10]}"#).unwrap(),
            );
            let error = parse_config(&pyjson::dumps(&Value::Dict(closed)), role == "send").err().unwrap().to_string();
            assert!(error.contains("transport") && error.contains("2147483647"), "{error}");
            let (config, _) = parse_config(&text, role == "send").unwrap();
            assert!(config.transport == Transport::Usb && config.streams == Some(fds));
            if role == "send" {
                assert!(producer(vec![exe.clone().into(), "--pd-config".into(), path.clone().into()]).is_err());
            } else {
                let mut opts = fake_options(&[]);
                opts.executable = exe.clone();
                opts.engine_options = vec!["--pd-config".into(), path.clone()];
                let Err(error) = BatchedEngineBackend::start(opts.clone()) else { panic!("launcher accepted") };
                assert!(format!("{error:?}").contains("direct subprocess"));
                opts.launcher = None;
                assert!(BatchedEngineBackend::start(opts).is_err());
            }
            assert_eq!(scratch.read("engine.received"), format!("{fds:?}"));
            std::fs::remove_file(scratch.file("engine.received")).unwrap();
        }
    }

    #[test]
    fn usb4_child_inheritance_does_not_expose_other_cloexec_descriptors() {
        let sockets: Vec<_> = (0..4).map(|_| UnixStream::pair().unwrap()).collect();
        let lanes = std::array::from_fn(|i| sockets[i].0.as_raw_fd());
        // A trusted supervisor leaves these descriptors inheritable on exec.
        // Test the transition explicitly since UnixStream::pair starts CLOEXEC.
        for fd in lanes {
            // SAFETY: only the test-owned socket pairs have their flags changed.
            assert_eq!(unsafe { libc::fcntl(fd, libc::F_SETFD, 0) }, 0);
        }
        protect_streams(lanes).unwrap();
        let hidden = sockets[0].1.as_raw_fd();
        let mut child = Command::new("sh");
        child
            .arg("-c")
            .arg(format!(
                "test ! -e /proc/self/fd/{hidden} || exit 1; for f do test -S /proc/self/fd/$f || exit 1; done"
            ))
            .arg("sh")
            .args(lanes.map(|f| f.to_string()));
        inherit_streams(&mut child, Some(lanes));
        assert!(child.status().unwrap().success());
        for fd in lanes {
            // SAFETY: F_GETFD only reads the flags of the live socket.
            assert_eq!(unsafe { libc::fcntl(fd, libc::F_GETFD) }, libc::FD_CLOEXEC);
        }
    }

    #[test]
    fn usb4_rejects_files_and_other_devices_before_changing_any_flags() {
        let sockets: Vec<_> = (0..4).map(|_| UnixStream::pair().unwrap()).collect();
        let mut lanes: [i32; 4] = std::array::from_fn(|i| sockets[i].0.as_raw_fd());
        // SAFETY: only the test-owned socket has its flags changed.
        assert_eq!(unsafe { libc::fcntl(lanes[0], libc::F_SETFD, 0) }, 0);
        // A regular file, and a character device with another major number.
        for path in [std::env::current_exe().unwrap(), "/dev/null".into()] {
            let file = std::fs::File::open(path).unwrap();
            lanes[3] = file.as_raw_fd();
            let error = protect_streams(lanes).unwrap_err().to_string();
            assert!(error.contains("not a USB4STREAM device"), "{error}");
            // SAFETY: F_GETFD only reads the flags of the live socket.
            assert_eq!(unsafe { libc::fcntl(lanes[0], libc::F_GETFD) }, 0);
        }
    }

    #[test]
    fn usb4_decoder_fence_refuses_credit_and_stops_remote_offers() {
        use super::super::testkit::{scripted, v};
        for (transport, message, expected) in [
            (Transport::Usb, "USB4 group fenced", true),
            (Transport::Usb, "PD reservation exceeds receiver limits", false),
            (Transport::Tcp, "USB4 group fenced", false),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let mut cfg = loopback_config(&listener);
            cfg.transport = transport;
            let mut s = scripted();
            Arc::get_mut(&mut s.batch.shared).unwrap().pd =
                Some(Box::new(Router { config: Some(cfg.clone()), ..Router::default() }));
            s.link.push([
                v(&format!(r#"{{"event":"error","recoverable":true,"error":"{message}"}}"#)),
                v(r#"{"event":"batch_end","op":"pd_reserve"}"#),
            ]);
            let until = Instant::now() + Duration::from_secs(5);
            let error = std::thread::scope(|scope| {
                let submitter = scope.spawn(|| {
                    submit_reserved(VALID, &cfg, until, Execution::for_rows(3), &mut || false, |gone| {
                        Lease::new(&cfg.admission, "c".repeat(64)).wait(3, false, 8, until, gone)
                    })
                    .unwrap_err()
                });
                while !submitter.is_finished() {
                    s.batch.work_once().unwrap();
                    std::thread::sleep(Duration::from_millis(1));
                }
                submitter.join().unwrap()
            });
            assert_eq!(is_fenced(&error), expected, "{error}");
            assert_eq!(cfg.admission.fenced.load(std::sync::atomic::Ordering::Acquire), expected);
            // No credit was granted, so there is no producer work or cancel.
            assert_eq!(listener.accept().unwrap_err().kind(), io::ErrorKind::WouldBlock);
            assert_eq!(s.link.ops(), ["pd_reserve"]);
            assert!(lock(&cfg.admission.queue).control.is_empty());
        }
    }

    #[test]
    fn usb4_transport_is_explicit_and_rejects_malformed_descriptor_sets() {
        let read = |s: &str| transport_fds(Some(&pyjson::loads(s).unwrap()));
        assert_eq!(transport_fds(None).unwrap(), None);
        assert_eq!(read(r#"{"kind":"tcp"}"#).unwrap(), None);
        assert_eq!(read(r#"{"kind":"usb4stream-v1","fds":[20,21,22,23]}"#).unwrap(), Some([20, 21, 22, 23]));
        for bad in [
            "null",
            r#"{"kind":"other"}"#,
            r#"{"kind":"tcp","fds":[]}"#,
            r#"{"kind":"usb4stream-v1","fds":[20,21,22]}"#,
            r#"{"kind":"usb4stream-v1","fds":[20,21,22,20]}"#,
            r#"{"kind":"usb4stream-v1","fds":[1,21,22,23]}"#,
            r#"{"kind":"usb4stream-v1","fds":[20,21,22,23.0]}"#,
            r#"{"kind":"usb4stream-v1","fds":[20,21,22,23],"spin":true}"#,
            r#"{"kind":"usb4stream-v1","fds":[20,21,22,23],"fallback":"tcp"}"#,
            r#"{"kind":"usb4stream-v1","fds":[20,21,22,23],"fallback":true}"#,
        ] {
            assert!(read(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn pd_options_fail_closed_and_leave_ordinary_arguments_alone() {
        let mut args = vec!["--streams".to_owned(), "8".to_owned()];
        let original = args.clone();
        assert!(parse_options(&mut args, false).unwrap().is_none());
        assert_eq!(args, original);
        assert!(parse_options(&mut args, true).is_err());
    }

    #[test]
    fn pd_json_rejects_duplicate_unknown_and_mistyped_fields() {
        for (text, reason) in [
            (r#"{"role":"recv","role":"send"}"#, "duplicate"),
            (r#"{"role":"recv","key":"secret"}"#, "unknown"),
            (r#"{"role":"recv","threshold":0}"#, "threshold"),
            (r#"{"role":"recv","max-rows":262145}"#, "max-rows"),
            (r#"{"role":"recv","port":"7771"}"#, "port"),
            (r#"{"role":"recv","port":7771,"mtp":1}"#, "mtp"),
            (r#"{"role":"recv","port":7771,"mtp":false,"control":"not-an-ip"}"#, "control"),
        ] {
            let error = parse_config(text, false).err().unwrap().to_string();
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn pd_rails_accept_only_private_and_loopback_addresses() {
        use std::net::Ipv4Addr;
        let result = |rails: &[Ipv4Addr; 4]| {
            let [first, second, third, fourth] = rails;
            let text = format!(
                r#"{{"role":"send","control":"{first}:7770","port":7771,"bind":"{first},{second}","peer":"{third},{fourth}","key-file":"/dev/null/missing","identity":"x"}}"#
            );
            parse_config(&text, true).err().unwrap().to_string()
        };
        let private = [[10, 9, 0, 1], [172, 16, 0, 1], [192, 168, 4, 2], [10, 9, 0, 2]].map(Ipv4Addr::from);
        let loopback = [1, 2, 3, 4].map(|host| Ipv4Addr::new(127, 0, 0, host));
        for rails in [private, loopback] {
            // An accepted address set goes on to the key file, which is missing.
            assert!(result(&rails).contains("key-file"));
            for public in 0..4 {
                let mut rails = rails;
                rails[public] = Ipv4Addr::new(203, 0, 113, 7);
                let error = result(&rails);
                assert!(error.contains("private"), "address {public}: {error}");
            }
        }
    }

    #[test]
    fn only_wire_options_reach_the_engine() {
        let key = std::env::temp_dir().join(format!("pd-cli-key-{}", std::process::id()));
        let mut file = std::fs::File::create_new(&key).unwrap();
        file.set_permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        file.write_all(&[1; 32]).unwrap();
        let path = key.with_extension("json");
        let mut config = std::fs::File::create_new(&path).unwrap();
        for sender in [false, true] {
            let role = if sender { "send" } else { "recv" };
            let text = format!(
                r#"{{"role":"{role}","control":"127.0.0.1:7770","port":7771,"bind":"127.0.0.1,127.0.0.2","peer":"127.0.0.1,127.0.0.3","key-file":{},"identity":"{}","mtp":true}}"#,
                pyjson::dumps(&Value::str(key.display().to_string())),
                "a".repeat(64)
            );
            assert!(parse_config(&text, !sender).is_err());
            config.set_len(0).unwrap();
            std::io::Seek::rewind(&mut config).unwrap();
            config.write_all(text.as_bytes()).unwrap();
            let mut flags = vec!["--pd-config".into(), path.display().to_string()];
            let parsed = parse_options(&mut flags, sender).unwrap().unwrap();
            assert_eq!(parsed.limit, 23552);
            assert_eq!(parsed.threshold, 4096);
            assert!(parsed.mtp);
            assert!(flags.contains(&"--pd-mtp".to_owned()));
            assert!(!flags
                .iter()
                .any(|s| matches!(s.as_str(), "--pd-config" | "--pd-control" | "--pd-threshold" | "127.0.0.1:7770")));
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(key).unwrap();
    }
    #[test]
    fn stalled_read_and_write_fail_closed_and_reap() {
        for write in [false, true] {
            let mut cmd = Command::new("sleep");
            let (child, mut input, mut output) = spawn_engine(cmd.arg("10"), Duration::from_millis(100)).unwrap();
            let pid = child.0.id();
            let before = Instant::now();
            let err = if write {
                command(&mut input, &mut output, "open", &"x".repeat(MAX)).unwrap_err()
            } else {
                event(&mut output).unwrap_err()
            };
            assert!(fatal(&err));
            drop(child);
            assert!(before.elapsed() < Duration::from_secs(3));
            // SAFETY: query only the process just reaped above, writing no status.
            let found = unsafe { libc::waitpid(pid as libc::pid_t, std::ptr::null_mut(), libc::WNOHANG) };
            assert_eq!(found, -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::ECHILD));
        }
    }
    #[test]
    fn child_death_observed_while_idle() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (mut child, _, _) = spawn_engine(&mut Command::new("true"), Duration::from_secs(2)).unwrap();
        assert!(fatal(&next_peer(&listener, &mut child).unwrap_err()));
        assert!(child.0.try_wait().unwrap().is_some());
    }
    #[test]
    fn idle_time_does_not_consume_command_deadline() {
        let (mut child, mut input, mut output) =
            spawn_engine(&mut Command::new("cat"), Duration::from_millis(20)).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        assert!(child.0.try_wait().unwrap().is_none());
        input.until = Instant::now() + Duration::from_secs(2);
        output.get_mut().until = input.until;
        command(&mut input, &mut output, "close", r#"{"event":"batch_end","op":"close"}"#).unwrap();
    }
    #[test]
    fn corrupt_or_truncated_engine_event_is_fatal() {
        for line in
            ["garbage\n", r#"{"event":"batch_end","op":"close"}"#, "{\"event\":\"batch_end\",\"op\":\"open\"}\n"]
        {
            let err = command(&mut Vec::new(), &mut line.as_bytes(), "close", "{}").unwrap_err();
            assert!(fatal(&err));
        }
    }
    #[test]
    fn engine_refusal_drains_to_next_request() {
        let mut events = br#"{"event":"error","recoverable":true}
{"event":"batch_end","op":"open"}
{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
"#
        .as_slice();
        let mut sink = Vec::new();
        assert!(!fatal(&command(&mut sink, &mut events, "open", "{}").unwrap_err()));
        command(&mut sink, &mut events, "open", "{}").unwrap();
    }
    #[test]
    fn uncached_count_is_tenant_scoped() {
        let r = Router::default();
        let t = Value::str("alice");
        lock(&r.recent).push_back((Some(t.clone()), vec![1, 2, 3].into()));
        assert_eq!(r.new_tokens(&[1, 2, 4, 5], Some(&t)), 2);
        assert_eq!(r.new_tokens(&[1, 2, 3], Some(&Value::str("bob"))), 3);
        assert_eq!(r.new_tokens(&[1, 2, 3], None), 3);
    }
    #[test]
    fn sampled_opt_in_is_decoder_only_and_strict() {
        let scratch = super::super::testkit::Scratch::new();
        let key = scratch.file("sampling-key");
        std::fs::write(&key, [42; 32]).unwrap();
        std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        for sender in [false, true] {
            let role = if sender { "send" } else { "recv" };
            let config = format!(
                r#"{{"role":"{role}","control":"127.0.0.1:7770","port":7771,
                "bind":"127.0.0.1,127.0.0.2","peer":"127.0.0.1,127.0.0.3","key-file":{},
                "identity":"{}","sampled":true,"mtp":true}}"#,
                pyjson::dumps(&Value::str(&key)),
                "a".repeat(64)
            );
            if sender {
                assert!(parse_config(&config, true).err().unwrap().to_string().contains("decoder"));
            } else {
                let (cfg, args) = parse_config(&config, false).unwrap();
                assert!(cfg.sampled && args.iter().any(|arg| arg == "--pd-sampled"));
            }
            let (cfg, disabled) =
                parse_config(&config.replace(r#""sampled":true"#, r#""sampled":false"#), sender).unwrap();
            assert!(!cfg.sampled && !disabled.iter().any(|arg| arg == "--pd-sampled"));
            assert!(parse_config(&config.replace(r#""sampled":true"#, r#""sampled":1"#), sender).is_err());
        }
    }

    #[test]
    fn sampled_dispatch_preserves_decoder_law_and_normalizes_only_the_producer() {
        for (spec, max_tokens, stale, temperature) in
            [(0i64, 1i64, false, 0.7), (7, 128, false, 0.7), (7, 128, true, 0.7), (0, 128, false, 0.0)]
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut cfg = loopback_config(&listener);
            cfg.sampled = true;
            cfg.mtp = true;
            let key = cfg.key.clone();
            let router = Router { config: Some(cfg), mtp: true, ..Router::default() };
            let fields = crate::dict! {
                "spec"=>spec,"max_tokens"=>max_tokens,"draft_head"=>"64k","draft_q"=>0.3,
                "draft_adapt"=>0i64,"mtp_prefix"=>256i64,"cache_control"=>"auto",
                "tenant"=>"c".repeat(64),"seed"=>u64::MAX,"temperature"=>temperature,"top_k"=>20i64,"top_p"=>0.8,"min_p"=>0.05,
                "presence_penalty"=>1.5,"frequency_penalty"=>0.25,"repetition_penalty"=>1.1
            };
            let ids = [7, 7, 1, 2, 3, 6];
            let (payload, _) = Payload::prepare(fields.clone(), &ids);
            let mut job = SchedJob::with_prompt(super::super::job::JobParts::new(payload.fields, 0.), payload.prompt);
            let mut request = Request::new("chat", "pd", max_tokens, spec);
            request.temperature = temperature;
            request.presence_penalty = 1.5;
            request.frequency_penalty = 0.25;
            request.repetition_penalty = 1.1;
            request.seed = u64::MAX;
            if stale {
                router.remember(&job, &[]);
            }
            let producer = std::thread::spawn(move || {
                listener.set_nonblocking(true).unwrap();
                let end = Instant::now() + Duration::from_secs(3);
                let mut stream = loop {
                    match listener.accept() {
                        Ok((s, _)) => break s,
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock && Instant::now() < end => {
                            std::thread::sleep(Duration::from_millis(5))
                        }
                        Err(e) => panic!("producer never contacted: {e}"),
                    }
                };
                stream.set_nonblocking(false).unwrap();
                let mut events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"prefill","cursor":6}
{"event":"batch_end","op":"close"}
"#
                .as_slice();
                let mut commands = Vec::new();
                prepare(&mut stream, &key, true, 6, &mut commands, &mut events).unwrap();
                let text = String::from_utf8(commands).unwrap();
                let open = pyjson::loads(text.lines().next().unwrap()).unwrap();
                let source = open.get("request").unwrap();
                assert_eq!(source.get("tenant").unwrap().as_str().unwrap(), "c".repeat(64));
                assert_eq!(crate::pyval::as_f64(source.get("temperature")), Some(0.));
                assert!(matches!(source.get("pd_full_logits"), Some(Value::Int(1))));
                for key in
                    ["seed", "top_k", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"]
                {
                    assert!(source.get(key).is_none(), "{key}");
                }
            });
            // Model the decoder worker approving one reservation on either
            // direct dispatch or the stale-prefix retry, never both.
            let until = Instant::now() + Duration::from_secs(4);
            let (retry, ticket) = std::thread::scope(|scope| {
                let worker = scope.spawn(|| loop {
                    if let Some(control) = router.control() {
                        let Control::Reserve { ticket, rows, mtp, reply, .. } = control else {
                            panic!("unexpected cancellation before reservation");
                        };
                        assert_eq!((rows, mtp), (ids.len(), spec > 0));
                        reply.send(Some(true)).unwrap();
                        break ticket;
                    }
                    assert!(Instant::now() < until, "missing capacity request");
                    std::thread::sleep(Duration::from_millis(1));
                });
                let mut gone = || Instant::now() >= until;
                router.dispatch(&mut job, &ids, &request, &SubmitOptions::default(), &mut gone).unwrap();
                let retry = stale.then(|| {
                    assert_eq!(job.pd_threshold.swap(0, std::sync::atomic::Ordering::Relaxed), 3);
                    assert!(lock(&job.pd_lease).is_none());
                    router.prepare_miss(&job, 0).unwrap().run(&mut gone).unwrap().unwrap()
                });
                (retry, worker.join().unwrap())
            });
            producer.join().unwrap();
            let target = retry.as_ref().unwrap_or(&job.payload);
            let wire = pyjson::loads(target.prompt.as_ref().unwrap().line()).unwrap();
            assert_eq!(wire.get("pd_ticket").and_then(Value::as_str), Some(ticket.as_str()));
            assert!(wire.get("pd_full_logits").is_none());
            assert!(lock(&job.pd_lease).is_some());
            assert!(router.control().is_none());
            assert_eq!(wire.get("cache_control").and_then(Value::as_str), Some("refresh"));
            for (name, value) in fields.iter().filter(|(k, _)| k.as_str() != "cache_control") {
                assert_eq!(pyjson::dumps(wire.get(name).unwrap()), pyjson::dumps(value), "{name}");
            }
        }
    }

    #[test]
    fn sampled_excludes_phases_constraints_and_thinking_routes() {
        let mut r = Request::new("chat", "pd", 10, 7);
        r.temperature = 0.7;
        assert_eq!(local_reason(&r, false, true, 0, None), Some("mtp_disabled"));
        let law = crate::request::OutputSampling {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.9,
            min_p: 0.,
            presence_penalty: 0.,
            frequency_penalty: 0.,
            repetition_penalty: 1.,
        };
        r.output_sampling = Some(law.clone());
        assert_eq!(local_reason(&r, true, true, 0, None), Some("output_sampling"));
        r.output_sampling = None;
        r.tool_sampling = Some(law);
        assert_eq!(local_reason(&r, true, true, 0, None), Some("tool_sampling"));
        r.tool_sampling = None;
        r.constraint = Some(Value::Bool(true));
        assert_eq!(local_reason(&r, true, true, 0, None), Some("constraint"));
        r.constraint = None;
        r.think_moe_top_k = Some(4);
        assert_eq!(local_reason(&r, true, true, 0, None), Some("thinking_route"));
        let router = Router::default();
        router.report_local("mtp_disabled");
        let first = lock(&router.local_logs)["mtp_disabled"];
        router.report_local("mtp_disabled");
        assert_eq!(lock(&router.local_logs)["mtp_disabled"], first);
        lock(&router.local_logs).insert("mtp_disabled", Instant::now());
        router.report_local("mtp_disabled");
        assert!(lock(&router.local_logs)["mtp_disabled"] > Instant::now());
        assert_eq!(local_reason(&Request::new("chat", "pd", 1, 7), true, true, 0, None), Some("short_draft"));
    }

    #[test]
    fn sampled_continuation_and_size_limits_stay_local() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        for (rows, reason) in [(2, "below_threshold"), (7, "above_limit"), (4, "continuation")] {
            let mut config = loopback_config(&listener);
            config.sampled = true;
            let router = Router { config: Some(config), ..Router::default() };
            let ids = vec![3; rows];
            let (payload, _) = Payload::prepare(crate::dict! {"temperature"=>0.7,"spec"=>0,"max_tokens"=>8}, &ids);
            let mut job = SchedJob::with_prompt(super::super::job::JobParts::new(payload.fields, 0.), payload.prompt);
            let mut request = Request::new("chat", "pd", 8, 0);
            request.temperature = 0.7;
            let mut opts = SubmitOptions::default();
            if reason == "continuation" {
                router.remember(&job, &[]);
                opts.after = Some(job.clone());
            }
            router.dispatch(&mut job, &ids, &request, &opts, &mut || panic!("unexpected remote dispatch")).unwrap();
            assert_eq!(job.pd_threshold.load(std::sync::atomic::Ordering::Relaxed), 0);
            assert!(lock(&router.local_logs).contains_key(reason), "{reason}");
        }
    }

    #[test]
    fn non_greedy_spec_and_bypass_are_local() {
        let mut r = Request::new("chat", "pd", 10, 0);
        assert!(eligible(&r, false, false));
        r.spec = 2;
        assert!(!eligible(&r, false, false));
        r.spec = 0;
        r.cache_control = "bypass".into();
        assert!(!eligible(&r, false, false));
        r.cache_control = "auto".into();
        r.temperature = 0.7;
        assert!(!eligible(&r, false, false));
        assert!(eligible(&r, false, true));
        r.temperature = 0.;
        r.presence_penalty = 1.;
        assert!(!eligible(&r, false, false));
        assert!(eligible(&r, false, true));
        r.cache_control = "bypass".into();
        assert!(!eligible(&r, false, true));
    }
    fn loopback_config(listener: &TcpListener) -> Config {
        Config {
            streams: None,
            transport: Transport::Tcp,
            admission: Default::default(),
            bind: std::net::Ipv4Addr::LOCALHOST,
            peer: std::net::Ipv4Addr::LOCALHOST,
            addr: listener.local_addr().unwrap(),
            key: hmac::Key::new(hmac::HMAC_SHA256, &[3; 32]),
            threshold: 3,
            limit: 6,
            mtp: false,
            mtp_rows: None,
            sampled: false,
        }
    }

    // Each drive of the fake engine spends time in a real blocking chunk.
    struct SlowChunks {
        delay: Duration,
        started: Arc<std::sync::atomic::AtomicBool>,
    }
    impl Write for SlowChunks {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.windows(7).any(|s| s == b"prefill") {
                self.started.store(true, std::sync::atomic::Ordering::SeqCst);
                std::thread::sleep(self.delay);
            }
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn delayed_turn(listener: &TcpListener, cfg: &Config, engine: &mut SlowChunks, cancelled: bool) -> io::Result<()> {
        listener.set_nonblocking(true)?;
        let end = Instant::now() + Duration::from_secs(7);
        let mut stream = loop {
            match listener.accept() {
                Ok((s, _)) => break s,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock && Instant::now() < end => {
                    std::thread::sleep(Duration::from_millis(5))
                }
                Err(e) => return Err(e),
            }
        };
        stream.set_nonblocking(false)?;
        let mut events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"prefill","cursor":1}
{"event":"batch_end","op":"prefill","cursor":2}
{"event":"batch_end","op":"prefill","cursor":3}
{"event":"batch_end","op":"close"}
"#
        .as_slice();
        if cancelled {
            // The engine receives close immediately after its first chunk.
            events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"prefill","cursor":1}
{"event":"batch_end","op":"close"}
"#
            .as_slice();
        }
        let result = prepare(&mut stream, &cfg.key, false, 6, engine, &mut events);
        assert!(events.is_empty());
        result
    }

    #[test]
    fn cancellation_grace_covers_one_complete_chunk() {
        assert_eq!(DRAIN, CHUNK_IDLE);
    }

    #[test]
    fn prefill_budget_scales_with_prompt_rows() {
        assert_eq!(prefill_budget(1), Duration::from_secs(21));
        assert_eq!(prefill_budget(1000), Duration::from_secs(21));
        assert_eq!(prefill_budget(1001), Duration::from_secs(22));
        assert_eq!(Execution::for_rows(262144).total, Duration::from_secs(283));
    }

    // A send that outlives the engine watchdog ends the producer, also when only the receiver is slow.
    #[test]
    fn wire_limits_end_a_stalled_send_inside_the_engine_budget() {
        let header = include_str!("../../../../engine/serve/pd_wire.h");
        let limit = |name: &str| {
            let (_, value) = header.split_once(&format!("constexpr int {name} = ")).expect(name);
            Duration::from_millis(value.split_once(';').unwrap().0.parse().unwrap())
        };
        assert_eq!(limit("kPayloadMs"), CHUNK_IDLE);
        assert!(header.contains("int timeout_ms = kPayloadMs;"));
        let send = limit("kConnectMs") + limit("kHandshakeMs") + limit("kPayloadMs");
        for rows in [1, 23552, 262144] {
            // The last chunk can start just before the decoder gives up, so it needs its full time too.
            assert!(engine_budget(rows) > UPLOAD + prefill_budget(rows) + CHUNK_IDLE + send);
        }
    }

    // The two sides of the engine protocol keep the same texts.
    #[test]
    fn engine_reports_the_terminal_texts_that_this_side_reads() {
        let engine = include_str!("../../../../engine/serve/batch_session_prefill.h");
        for text in [FENCED_MESSAGE, TRANSFER_FAILED_MESSAGE] {
            assert!(engine.contains(&format!("FailRequest(id, \"{text}\")")), "{text}");
        }
    }

    #[test]
    fn producer_progress_reaches_the_authenticated_client_before_ready() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                let mut engine = SlowChunks { delay: Duration::from_millis(350), started: Default::default() };
                delayed_turn(&listener, &cfg, &mut engine, false).unwrap();
            });
            // Each chunk fits. Without the intermediate cursors this takes
            // more than one idle period, so a terminal ACK alone cannot pass.
            let budget = Execution { total: Duration::from_secs(4), idle: Duration::from_millis(800) };
            submit_until(VALID, &cfg, Instant::now() + QUEUE_WAIT, budget, &mut || false).unwrap();
            server.join().unwrap();
        });
    }

    #[test]
    fn progressing_prompt_exhaustion_drains_without_cooldown() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                let (mut stream, _) = listener.accept().unwrap();
                // Report progress immediately. Hold the second chunk until the
                // client closes its socket instead of racing two sleep timers.
                struct HoldLast {
                    socket: TcpStream,
                    chunks: usize,
                }
                impl Write for HoldLast {
                    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                        if bytes.windows(7).any(|s| s == b"prefill") {
                            self.chunks += 1;
                            if self.chunks == 2 {
                                self.socket.set_read_timeout(Some(Duration::from_secs(6)))?;
                                assert_eq!(self.socket.read(&mut [0; 1])?, 0);
                            }
                        }
                        Ok(bytes.len())
                    }
                    fn flush(&mut self) -> io::Result<()> {
                        Ok(())
                    }
                }
                let mut engine = HoldLast { socket: stream.try_clone().unwrap(), chunks: 0 };
                let mut events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"prefill","cursor":1}
{"event":"batch_end","op":"prefill","cursor":3}
{"event":"batch_end","op":"close"}
"#
                .as_slice();
                let _ = prepare(&mut stream, &cfg.key, false, 6, &mut engine, &mut events);
                assert!(events.is_empty());
            });
            let budget = Execution { total: Duration::from_secs(1), idle: Duration::from_secs(4) };
            let err = submit_until(VALID, &cfg, Instant::now() + QUEUE_WAIT, budget, &mut || false).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::Interrupted);
            server.join().unwrap();
        });
        let q = lock(&cfg.admission.queue);
        assert!(q.retry_after.is_none());
        assert!(q.draining_until.is_some_and(|t| t > Instant::now()));
    }

    #[test]
    fn producer_renews_both_engine_deadlines_for_each_request() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        let (parent, mut fake) = UnixStream::pair().unwrap();
        let mut input = EngineIo { stream: parent.try_clone().unwrap(), until: Instant::now() };
        let mut output = BufReader::new(EngineIo { stream: parent, until: Instant::now() });
        for _ in 0..2 {
            input.until = Instant::now();
            output.get_mut().until = Instant::now();
            fake.write_all(
                br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"prefill","cursor":3}
{"event":"batch_end","op":"close"}
"#,
            )
            .unwrap();
            std::thread::scope(|scope| {
                let client = scope.spawn(|| remote(VALID, &cfg, &mut || false));
                let (mut stream, _) = listener.accept().unwrap();
                let before = Instant::now();
                let nonce = control_link::authenticate(&mut stream, (&cfg.key, cfg.transport), || false).unwrap();
                serve_request(&mut stream, &nonce, &cfg, &mut input, &mut output).unwrap();
                assert!(input.until >= before + engine_budget(cfg.limit));
                assert_eq!(input.until, output.get_ref().until);
                client.join().unwrap().unwrap();
            });
        }
    }

    #[test]
    fn two_healthy_prefills_get_separate_queue_and_execution_budgets() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                let mut engine = SlowChunks { delay: Duration::from_millis(225), started: started.clone() };
                delayed_turn(&listener, &cfg, &mut engine, false).unwrap();
                delayed_turn(&listener, &cfg, &mut engine, false).unwrap();
            });
            let first = scope.spawn(|| remote(VALID, &cfg, &mut || false));
            super::super::testkit::wait_for("first chunk", || started.load(std::sync::atomic::Ordering::SeqCst));
            // Scale a 100 s queue wait and two 68 s jobs down by 100.
            remote_until(VALID, &cfg, Instant::now() + Duration::from_secs(1), &mut || false).unwrap();
            first.join().unwrap().unwrap();
            server.join().unwrap();
        });
        assert!(lock(&cfg.admission.queue).retry_after.is_none());
    }

    #[test]
    fn cancelled_chunk_does_not_poison_the_next_handshake() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                let mut engine = SlowChunks { delay: Duration::from_secs(3), started: started.clone() };
                assert!(!fatal(&delayed_turn(&listener, &cfg, &mut engine, true).unwrap_err()));
                engine.delay = Duration::ZERO;
                delayed_turn(&listener, &cfg, &mut engine, false).unwrap();
            });
            assert!(remote(VALID, &cfg, &mut || started.load(std::sync::atomic::Ordering::SeqCst)).is_err());
            remote(VALID, &cfg, &mut || false).unwrap();
            server.join().unwrap();
        });
        assert!(lock(&cfg.admission.queue).retry_after.is_none());
    }

    #[test]
    fn authenticated_refusal_does_not_trip_the_circuit() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                let (mut stream, _) = listener.accept().unwrap();
                let mut events = br#"{"event":"error","error":"capacity"}
{"event":"batch_end","op":"open"}
"#
                .as_slice();
                assert!(prepare(&mut stream, &cfg.key, false, 6, &mut Vec::new(), &mut events).is_err());
            });
            assert!(remote(VALID, &cfg, &mut || false).is_err());
            server.join().unwrap();
        });
        assert!(lock(&cfg.admission.queue).retry_after.is_none());
    }
    // The link or the receiver failed, so the next prompt would spend its prefill on the same fault.
    #[test]
    fn failed_transfer_starts_the_cooldown_and_a_refusal_does_not() {
        for (error, cooldown) in [("PD transfer failed", true), ("an image file could not be opened", false)] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let cfg = loopback_config(&listener);
            std::thread::scope(|scope| {
                let server = scope.spawn(|| {
                    let (mut stream, _) = listener.accept().unwrap();
                    let events = format!(
                        r#"{{"event":"opened","request_id":1}}
{{"event":"batch_end","op":"open"}}
{{"event":"error","request_id":1,"recoverable":true,"error":"{error}"}}
{{"event":"batch_end","op":"prefill"}}
"#
                    );
                    let result = prepare(&mut stream, &cfg.key, false, 6, &mut Vec::new(), &mut events.as_bytes());
                    assert!(!fatal(&result.unwrap_err()));
                });
                assert!(!is_fenced(&remote(VALID, &cfg, &mut || false).unwrap_err()));
                server.join().unwrap();
            });
            assert_eq!(lock(&cfg.admission.queue).retry_after.is_some(), cooldown, "{error}");
        }
    }

    #[test]
    fn authenticated_progress_covers_long_prefills_but_not_hung_chunks() {
        assert!(prefill_budget(262144) > Duration::from_secs(110));
        assert!(engine_budget(262144) > prefill_budget(262144) + Duration::from_secs(5));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        let mut client = TcpStream::connect(cfg.addr).unwrap();
        let mut peer = listener.accept().unwrap().0;
        let nonce = [1; 32];
        let tag = [2; 32];
        let frame = |n| status_frame(&cfg.key, &nonce, &tag, n);
        let run = |socket: &mut TcpStream| {
            await_status(
                socket,
                &cfg.key,
                &nonce,
                &tag,
                Instant::now() + Duration::from_secs(4),
                Duration::from_millis(300),
                &mut || false,
            )
        };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for n in [1, 2, 3, READY] {
                    std::thread::sleep(Duration::from_millis(130));
                    peer.write_all(&frame(n)).unwrap();
                }
            });
            run(&mut client).unwrap();
        });
        // A progress frame cannot extend the idle limit by replay.
        peer.write_all(&frame(1)).unwrap();
        peer.write_all(&frame(1)).unwrap();
        assert_eq!(run(&mut client).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        let start = Instant::now();
        assert_eq!(run(&mut client).unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn healthy_backlog_does_not_consume_the_next_handshake() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        let until = Instant::now() + Duration::from_secs(8);
        let first = cfg.admission.enter(until, &mut || false).unwrap();
        std::thread::scope(|scope| {
            let queued = scope.spawn(|| remote_until(VALID, &cfg, until, &mut || false));
            while lock(&cfg.admission.queue).tickets.len() != 2 {
                assert!(Instant::now() < until);
                std::thread::sleep(Duration::from_millis(5));
            }
            std::thread::sleep(HANDSHAKE + POLL);
            listener.set_nonblocking(true).unwrap();
            assert_eq!(listener.accept().unwrap_err().kind(), io::ErrorKind::WouldBlock);
            drop(first);
            let mut stream = loop {
                match listener.accept() {
                    Ok((s, _)) => break s,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock && Instant::now() < until => {
                        std::thread::sleep(Duration::from_millis(5))
                    }
                    Err(e) => panic!("no handshake after admission: {e}"),
                }
            };
            let mut events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"prefill","cursor":3}
{"event":"batch_end","op":"close"}
"#
            .as_slice();
            prepare(&mut stream, &cfg.key, false, 6, &mut Vec::new(), &mut events).unwrap();
            queued.join().unwrap().unwrap();
        });
    }

    #[test]
    fn queue_wait_and_cooldown_do_not_penalize_cancellation() {
        let socket = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&socket);
        let first = cfg.admission.enter(Instant::now() + QUEUE_WAIT, &mut || false).unwrap();
        assert_eq!(remote(VALID, &cfg, &mut || true).unwrap_err().kind(), io::ErrorKind::ConnectionAborted);
        assert_eq!(
            remote_until(VALID, &cfg, Instant::now() + POLL, &mut || false).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        assert_eq!(lock(&cfg.admission.queue).tickets.len(), 1);
        drop(first);
        assert!(lock(&cfg.admission.queue).retry_after.is_none());
        // A genuine peer failure suppresses a second connection, even on a clone.
        assert_eq!(
            remote_until(VALID, &cfg, Instant::now() + POLL, &mut || false).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        assert_eq!(remote(VALID, &cfg.clone(), &mut || false).unwrap_err().kind(), io::ErrorKind::WouldBlock);
        socket.set_nonblocking(true).unwrap();
        socket.accept().unwrap();
        assert_eq!(socket.accept().unwrap_err().kind(), io::ErrorKind::WouldBlock);
    }

    #[test]
    fn hung_producer_has_a_short_handshake_deadline() {
        let socket = TcpListener::bind("127.0.0.1:0").unwrap();
        let start = Instant::now();
        // TCP connects but the peer never sends its nonce. The escape hatch
        // keeps this regression bounded even on a build with no deadline.
        let error = dispatch_payload(
            b"unused",
            socket.local_addr().unwrap(),
            hmac::Key::new(hmac::HMAC_SHA256, &[1; 32]),
            &mut || start.elapsed() >= Duration::from_secs(5),
        )
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(start.elapsed() < Duration::from_secs(4));
    }
    #[test]
    fn client_disconnect_interrupts_wait_for_nonce() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut calls = 0;
        let err = dispatch_payload(
            b"unused",
            listener.local_addr().unwrap(),
            hmac::Key::new(hmac::HMAC_SHA256, &[1; 32]),
            &mut || {
                calls += 1;
                calls > 2
            },
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::ConnectionAborted);
        let mut stream = listener.accept().unwrap().0;
        let mut challenge = [0; 32];
        stream.read_exact(&mut challenge).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(), 0);
    }
    const VALID:&[u8]=br#"{"ids":[1,2,3],"pd_ticket":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","max_tokens":1,"spec":0,"cache_control":"auto"}"#;
    #[test]
    fn xhigh_does_not_imply_greedy_or_disable_speculation() {
        use crate::api::{validate_request, ValidateOptions};
        let mut options = ValidateOptions::new("pd");
        options.default_mtp_prefix = crate::request::default_mtp_window(true);
        options.defaults.temperature = 1.0; // Qwen4 vendor thinking default
        let mut body = crate::dict! {
            "messages" => Value::List(vec![Value::Dict(crate::dict!{"role"=>"user","content"=>"hello"})]),
            "reasoning_effort" => "xhigh", "max_tokens" => 128i64,
        };
        let parse = |b| validate_request(&Value::Dict(b), "chat", &options).unwrap();
        let sampled = parse(body.clone());
        assert!(sampled.enable_thinking);
        assert_eq!(sampled.reasoning_effort, "xhigh");
        assert_eq!((sampled.spec, sampled.mtp_prefix, sampled.temperature), (7, 0, 1.0));
        assert!(!eligible(&sampled, true, false));
        assert!(eligible(&sampled, true, true));
        assert!(!eligible(&sampled, false, true));
        body.insert("temperature".into(), Value::Float(0.0));
        let greedy = parse(body.clone());
        assert!(!eligible(&greedy, false, false));
        assert!(eligible(&greedy, true, false));
        body.insert("spec".into(), Value::Int(0));
        assert!(eligible(&parse(body), false, false));
    }

    #[test]
    fn mtp_is_opt_in_and_preserves_draft_payload() {
        let mut router = Router::default();
        let mut r = Request::new("chat", "pd", 128, 7);
        assert!(!eligible(&r, router.mtp, false));
        for head in ["--dflash", "--draft-blocks", "--lora"] {
            router.configure_mtp(true, &[head.into()], false);
            assert!(!eligible(&r, router.mtp, false));
        }
        router.configure_mtp(true, &["--lora".into(), "adapter".into()], true);
        assert!(eligible(&r, router.mtp, false));
        router.configure_mtp(true, &["--lora=adapter".into(), "--dflash".into()], true);
        assert!(!eligible(&r, router.mtp, false));
        router.configure_mtp(true, &[], false);
        assert!(eligible(&r, router.mtp, false));
        r.max_tokens = 1;
        assert!(!eligible(&r, router.mtp, false));
        r.max_tokens = 128;
        r.temperature = 0.3;
        assert!(!eligible(&r, router.mtp, false));
        for spec in [1i64, 7] {
            for window in [0i64, 256, 4096] {
                let fields = crate::dict! {"spec"=>spec,"max_tokens"=>128i64,"draft_head"=>"64k","draft_q"=>0.3,
                "draft_adapt"=>0i64,"mtp_prefix"=>window,"lookup"=>7i64,"lookup_min"=>8i64,"cache_control"=>"auto",
                "pd_ticket"=>"a".repeat(64)};
                let (source, _) = prepare_source(&fields, &[1, 2, 3], spec);
                let encoded = source.prompt.as_ref().unwrap().line();
                assert_eq!(validate_payload(encoded, true, None).unwrap(), 3);
                assert!(validate_payload(encoded, false, None).is_err());
                assert!(matches!(source.fields.get("max_tokens"), Some(Value::Int(2))));
                for (k, v) in fields.iter().filter(|(k, _)| k.as_str() != "max_tokens") {
                    assert_eq!(crate::pyval::dumps_log(v), crate::pyval::dumps_log(&source.fields[k]));
                }
            }
        }
    }
    #[test]
    fn model_mismatch_and_payload_rejection() {
        assert!(supports_model("qwen4_moe", 248320, 40, 2048));
        assert!(!supports_model("unknown", 248320, 40, 2048));
        assert!(!supports_model("qwen4_moe", 248321, 40, 2048));
        let text = std::str::from_utf8(VALID).unwrap();
        assert_eq!(validate_payload(text, false, None).unwrap(), 3);
        for bad in ["[]", "[-1]", "[248320]", "[1.5]"] {
            assert!(validate_payload(&text.replace("[1,2,3]", bad), false, None).is_err());
        }
        assert!(validate_payload(&text.replace("aaaa", "????"), false, None).is_err());
    }

    #[test]
    fn thinking_dry_strips_from_pd_producer_and_requires_pd_sampled() {
        // H1 regression: default thinking chat injects thinking_dry/in_thinking/think_end_id.
        // prepare_source must strip them and enable pd_full_logits=1 so remote prefill stays active.
        for temp in [0.0f64, 0.7] {
            let fields = crate::dict! {
                "spec" => 0i64,
                "max_tokens" => 128i64,
                "temperature" => temp,
                "top_k" => 20i64,
                "seed" => 7i64,
                "cache_control" => "auto",
                "pd_ticket" => "a".repeat(64),
                "in_thinking" => 1i64,
                "think_end_id" => 248069i64,
                "thinking_dry" => crate::thinking_loop::thinking_dry_spec()
            };
            let (source, _) = prepare_source(&fields, &[1, 2, 3], 0);
            assert!(!source.fields.contains_key("thinking_dry"));
            assert!(!source.fields.contains_key("in_thinking"));
            assert!(!source.fields.contains_key("think_end_id"));
            assert!(matches!(source.fields.get("pd_full_logits"), Some(Value::Int(1))));
            assert!(matches!(source.fields.get("temperature"), Some(Value::Float(t)) if *t == 0.0));
            let encoded = source.prompt.as_ref().unwrap().line();
            assert_eq!(validate_payload(encoded, false, None).unwrap(), 3);
        }

        // Router dispatch requires --pd-sampled when thinking_dry is present.
        let req = crate::request::Request::new("chat", "crucible", 16, 0);
        let mut dry_fields = crate::dict! {
            "thinking_dry" => crate::thinking_loop::thinking_dry_spec(),
            "in_thinking" => 1i64,
            "think_end_id" => 248069i64
        };
        assert_eq!(dispatch_local_reason(&req, false, false, 3, None, &dry_fields, false), Some("sampled_disabled"));
        assert_eq!(dispatch_local_reason(&req, false, true, 3, None, &dry_fields, false), None);
        dry_fields.clear();
        assert_eq!(dispatch_local_reason(&req, false, false, 3, None, &dry_fields, false), None);
    }
    #[test]
    fn capacity_error_is_request_local_and_drains_its_boundary() {
        use super::super::testkit::{scripted, v};
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        let mut s = scripted();
        Arc::get_mut(&mut s.batch.shared).unwrap().pd =
            Some(Box::new(Router { config: Some(cfg.clone()), ..Router::default() }));
        for accepted in [None, Some(true)] {
            let (reply, rx) = std::sync::mpsc::sync_channel(1);
            lock(&cfg.admission.queue).control.push_back(Control::Reserve {
                ticket: "a".repeat(64),
                rows: 3,
                mtp: false,
                local_need: None,
                reply,
            });
            let event = if accepted.is_none() {
                v(r#"{"event":"error","recoverable":true,"error":"PD reservation exceeds receiver limits"}"#)
            } else {
                v(r#"{"event":"pd_capacity","accepted":true}"#)
            };
            s.link.push([event, v(r#"{"event":"batch_end","op":"pd_reserve"}"#)]);
            s.batch.work_once().unwrap();
            assert_eq!(rx.try_recv().unwrap(), accepted);
        }
    }

    #[test]
    fn capacity_lease_release_and_local_recompute_are_visible() {
        use super::super::testkit::{job, scripted, v};
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        let mut s = scripted();
        Arc::get_mut(&mut s.batch.shared).unwrap().pd =
            Some(Box::new(Router { config: Some(cfg.clone()), ..Router::default() }));
        let lease = || Lease { admission: cfg.admission.clone(), ticket: "b".repeat(64), outstanding: true };
        let queued = job(r#"{"ids":[1,2,3],"spec":0,"max_tokens":2}"#);
        queued.cancel_job();
        assert!(lease().attach(&queued, &mut || false).is_err());
        assert!(lock(&queued.pd_lease).is_none());
        assert!(lease().attach(&job(r#"{"ids":[1]}"#), &mut || true).is_err());
        let waiting = job(r#"{"ids":[1,2,3],"spec":0,"max_tokens":2}"#);
        lease().attach(&waiting, &mut || false).unwrap();
        s.batch.shared.add_pending(3);
        s.batch.waiting.push_back(waiting.clone());
        waiting.cancel_job();
        assert!(s.batch.sweep_cancelled());
        assert!(lock(&waiting.pd_lease).is_none());
        for _ in 0..3 {
            assert!(matches!(lock(&cfg.admission.queue).control.pop_front(), Some(Control::Cancel(_))));
        }
        let live = job(r#"{"ids":[1,2,3],"spec":0,"max_tokens":2}"#);
        lease().attach(&live, &mut || false).unwrap();
        s.batch.free_contexts.push(128);
        s.link.push([
            v(r#"{"event":"opened","request_id":1,"slot_generation":1,"slot_context":128,"cached_tokens":0}"#),
            v(r#"{"event":"batch_end","op":"open"}"#),
        ]);
        s.batch.open(&live, 128).unwrap();
        assert!(lock(&live.pd_lease).is_none());
        assert!(lock(&cfg.admission.queue).control.is_empty());
        assert!(s.sink.lines().iter().any(|l| l.contains("pd_duplicate rows=3 cached=0")));
    }

    #[test]
    fn capacity_controls_wake_an_idle_decoder_worker() {
        use super::super::sync::Event;
        let scratch = super::super::testkit::Scratch::new();
        let key = scratch.file("wake-key");
        std::fs::write(&key, [42; 32]).unwrap();
        std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        let config = scratch.file("wake.json");
        let text = format!(
            r#"{{"role":"recv","control":"127.0.0.1:7770","port":7771,"bind":"127.0.0.2,127.0.0.4",
            "peer":"127.0.0.1,127.0.0.3","key-file":{},"identity":"{}"}}"#,
            pyjson::dumps(&Value::str(&key)),
            "a".repeat(64)
        );
        std::fs::write(&config, text).unwrap();
        let ready = Arc::new(Event::new());
        let mut options = vec!["--pd-config".to_owned(), config];
        let router = Router::from_options(&mut options, &ready).unwrap().unwrap();
        let admission = router.config.as_ref().unwrap().admission.clone();
        let mut lease = Lease::new(&admission, "c".repeat(64));
        let gone = &mut || {
            if let Some(Control::Reserve { reply, .. }) = lock(&admission.queue).control.pop_front() {
                // The wake must follow the enqueue, or the worker could miss it.
                assert!(ready.is_set(), "a reservation must wake the worker");
                ready.clear();
                reply.send(Some(true)).unwrap();
            }
            false
        };
        lease.wait(3, false, 2, Instant::now() + Duration::from_secs(2), gone).unwrap();
        assert!(!ready.is_set());
        drop(lease);
        assert!(ready.is_set(), "a cancelled reservation must wake the worker");
        assert!(matches!(lock(&admission.queue).control.pop_front(), Some(Control::Cancel(_))));
    }

    #[test]
    fn key_file_must_be_private() {
        let scratch = super::super::testkit::Scratch::new();
        let key = scratch.file("mode-key");
        std::fs::write(&key, [42; 32]).unwrap();
        let text = format!(
            r#"{{"role":"recv","control":"127.0.0.1:7770","port":7771,"bind":"127.0.0.2,127.0.0.4",
            "peer":"127.0.0.1,127.0.0.3","key-file":{},"identity":"{}"}}"#,
            pyjson::dumps(&Value::str(&key)),
            "a".repeat(64)
        );
        for (mode, private) in [(0o600, true), (0o400, true), (0o640, false), (0o604, false), (0o610, false)] {
            std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(mode)).unwrap();
            match parse_config(&text, false) {
                Ok(_) => assert!(private, "{mode:o}"),
                Err(e) => assert!(!private && e.to_string().contains("chmod 600"), "{mode:o} {e}"),
            }
        }
    }

    #[test]
    fn capacity_shutdown_during_busy_wait_never_cancels_refused_credit() {
        let admission = Arc::new(Admission::default());
        let mut lease = Lease::new(&admission, "c".repeat(64));
        let mut refused = false;
        let gone = &mut || {
            if refused {
                return true;
            }
            if let Some(Control::Reserve { reply, .. }) = lock(&admission.queue).control.pop_front() {
                reply.send(Some(false)).unwrap();
                refused = true;
            }
            false
        };
        let err = lease.wait(3, false, 2, Instant::now() + Duration::from_secs(2), gone).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::ConnectionAborted);
        drop(lease);
        assert!(lock(&admission.queue).control.is_empty());
    }

    #[test]
    fn capacity_local_fallback_respects_short_slots_and_both_kinds_of_ready_ticket() {
        use super::super::testkit::{job, scripted, v};
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cfg = loopback_config(&listener);
        let mut s = scripted();
        Arc::get_mut(&mut s.batch.shared).unwrap().pd =
            Some(Box::new(Router { config: Some(cfg.clone()), ..Router::default() }));
        // Direct submissions have a ticket in the original payload. A stale
        // retry keeps the ticket only on its lease until admission.
        let ready = |name: &str, turn: &SchedJob| {
            let mut lease = Lease::new(&cfg.admission, name.repeat(64));
            lease
                .wait(3, false, turn.max_tokens(), Instant::now() + Duration::from_secs(2), &mut || {
                    if let Some(Control::Reserve { reply, .. }) = lock(&cfg.admission.queue).control.pop_front() {
                        reply.send(Some(true)).unwrap();
                    }
                    false
                })
                .unwrap();
            lease.attach(turn, &mut || false).unwrap();
        };
        let full = |s: &mut super::super::testkit::Scripted, need| {
            let (reply, rx) = std::sync::mpsc::sync_channel(1);
            lock(&cfg.admission.queue).control.push_back(Control::Reserve {
                ticket: "c".repeat(64),
                rows: 3,
                mtp: false,
                local_need: need,
                reply,
            });
            s.link.push([
                v(r#"{"event":"pd_capacity","accepted":false}"#),
                v(r#"{"event":"batch_end","op":"pd_reserve"}"#),
            ]);
            s.batch.work_once().unwrap();
            rx.try_recv().unwrap()
        };
        assert_eq!(full(&mut s, Some(4)), Some(false)); // every slot busy
        s.batch.free_contexts.push(4);
        assert_eq!(full(&mut s, None), Some(false)); // never bypass the first probe
        assert_eq!(full(&mut s, Some(5)), Some(false)); // insufficient output room
        let long = job(r#"{"ids":[1,2,3],"max_tokens":3,"pd_ticket":"large"}"#);
        ready("a", &long);
        assert_eq!(full(&mut s, Some(4)), None); // the free short slot cannot hold the earlier turn
        for direct in [true, false] {
            let prior = if direct {
                job(r#"{"ids":[1,2,3],"max_tokens":2,"pd_ticket":"ready"}"#)
            } else {
                job(r#"{"ids":[1,2,3],"max_tokens":2}"#)
            };
            ready("b", &prior);
            assert_eq!(full(&mut s, Some(4)), Some(false));
            lock(&prior.pd_lease).take().unwrap().claim();
            assert_eq!(full(&mut s, Some(4)), None);
        }
        assert!(lock(&cfg.admission.queue).retry_after.is_none());
        assert!(lock(&cfg.admission.queue).control.is_empty());
    }

    #[test]
    fn capacity_local_decision_releases_fifo_and_checks_disconnect_and_shutdown() {
        use super::super::testkit::{job, scripted, v};
        for stop in ["live", "cancel", "shutdown"] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let cfg = loopback_config(&listener);
            let mut s = scripted();
            s.batch.free_contexts.push(4);
            Arc::get_mut(&mut s.batch.shared).unwrap().pd =
                Some(Box::new(Router { config: Some(cfg.clone()), ..Router::default() }));
            let shared = s.batch.shared.clone();
            let turn = job(r#"{"ids":[1,2,3],"spec":0,"max_tokens":2}"#);
            let deciding_seen = std::sync::atomic::AtomicBool::new(false);
            std::thread::scope(|scope| {
                let submit = scope.spawn(|| {
                    let start = Instant::now();
                    cfg.prepare_job(&turn, &[1, 2, 3], 0, 3, &mut || {
                        let deciding = lock(&cfg.admission.queue)
                            .control
                            .iter()
                            .any(|msg| matches!(msg, Control::Reserve { local_need: Some(_), .. }));
                        if deciding {
                            if stop == "cancel" {
                                turn.cancel_job();
                            }
                            if stop == "shutdown" {
                                shared.closed.set();
                            }
                            deciding_seen.store(true, std::sync::atomic::Ordering::Release);
                        }
                        turn.is_cancelled() || shared.closed.is_set() || start.elapsed() > Duration::from_secs(3)
                    })
                });
                let until = Instant::now() + Duration::from_secs(2);
                for round in 0..2 {
                    while lock(&cfg.admission.queue).control.is_empty()
                        || (round == 1 && !deciding_seen.load(std::sync::atomic::Ordering::Acquire))
                    {
                        assert!(Instant::now() < until);
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    s.link.push([
                        v(r#"{"event":"pd_capacity","accepted":false}"#),
                        v(r#"{"event":"batch_end","op":"pd_reserve"}"#),
                    ]);
                    s.batch.work_once().unwrap();
                }
                let result = submit.join().unwrap();
                if stop == "live" {
                    assert!(result.unwrap().is_none());
                } else {
                    assert!(result.is_err());
                }
            });
            assert_eq!(listener.accept().unwrap_err().kind(), io::ErrorKind::WouldBlock);
            assert!(lock(&turn.pd_lease).is_none());
            let queue = lock(&cfg.admission.queue);
            assert!(queue.retry_after.is_none() && queue.tickets.is_empty());
        }
    }

    #[test]
    fn decoder_capacity_waits_before_connect_and_cancels_abandoned_ticket() {
        use super::super::testkit::{scripted, v};
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let config = loopback_config(&listener);
        let mut s = scripted();
        // Staging bytes and execution slots are independent. A submitted
        // request waiting on a full receiver does not occupy this free slot.
        s.batch.free_contexts.push(128);
        Arc::get_mut(&mut s.batch.shared).unwrap().pd =
            Some(Box::new(Router { config: Some(config.clone()), ..Router::default() }));
        let job = super::super::testkit::job(r#"{"ids":[1,2,3],"max_tokens":2,"spec":0}"#);
        std::thread::scope(|scope| {
            let pending = scope.spawn(|| {
                let start = Instant::now();
                config.prepare_job(&job, &[1, 2, 3], 0, 3, &mut || start.elapsed() > Duration::from_secs(5))
            });
            for accepted in [false, true] {
                s.link.push([
                    Value::Dict(crate::dict! {"event"=>"pd_capacity", "accepted"=>accepted}),
                    v(r#"{"event":"batch_end","op":"pd_reserve"}"#),
                ]);
                let n = s.link.ops().len();
                let until = Instant::now() + Duration::from_secs(2);
                while s.link.ops().len() == n {
                    assert!(Instant::now() < until);
                    s.batch.work_once().unwrap();
                    std::thread::sleep(Duration::from_millis(1));
                }
                if !accepted {
                    assert_eq!(listener.accept().unwrap_err().kind(), io::ErrorKind::WouldBlock);
                    assert!(!pending.is_finished());
                    assert_eq!(s.batch.free_contexts, [128]);
                    assert!(s.batch.waiting.is_empty());
                    // The submitter still holds its FIFO permit for another
                    // capacity check. Other local work can use the slot.
                    let local = super::super::testkit::job(r#"{"ids":[4],"max_tokens":1}"#);
                    s.batch.shared.add_pending(local.ids_len());
                    s.batch.waiting.push_back(local);
                    s.batch.open_stub = Some(Box::new(|_, slot| {
                        assert_eq!(slot, 128);
                        true
                    }));
                    assert!(s.batch.admit().unwrap());
                    assert!(s.batch.waiting.is_empty());
                }
            }
            let until = Instant::now() + Duration::from_secs(2);
            loop {
                match listener.accept() {
                    Ok((stream, _)) => {
                        drop(stream);
                        break;
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock && Instant::now() < until => {
                        std::thread::sleep(Duration::from_millis(1))
                    }
                    Err(e) => panic!("producer did not receive admitted request: {e}"),
                }
            }
            assert!(pending.join().unwrap().unwrap().is_none());
        });
        s.link.push([v(r#"{"event":"batch_end","op":"pd_cancel"}"#)]);
        s.batch.work_once().unwrap();
        assert_eq!(s.link.ops(), ["pd_reserve", "pd_reserve", "pd_cancel"]);
    }

    #[test]
    fn stale_prefix_admission_rechecks_actual_rows_and_keeps_original_for_fallback() {
        use std::sync::atomic::Ordering;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let config = loopback_config(&listener);
        let key = config.key.clone();
        let router = Router { config: Some(config), ..Default::default() };
        let ids = [1, 2, 3, 4];
        let local = || {
            let fields = crate::dict! {"spec"=>0,"cache_control"=>"auto","max_tokens"=>8};
            let (payload, _) = Payload::prepare(fields, &ids);
            SchedJob::with_prompt(super::super::job::JobParts::new(payload.fields, 0.), payload.prompt)
        };
        let mut job = local();
        let request = Request::new("chat", "pd", 8, 0);
        router.remember(&job, &[]);
        router
            .dispatch(&mut job, &ids, &request, &SubmitOptions::default(), &mut || panic!("warm dispatch waited"))
            .unwrap();
        assert_eq!(job.pd_threshold.swap(0, Ordering::Relaxed), 3);
        assert!(router.prepare_miss(&job, 2).is_none());
        assert!(router.prepare_miss(&job, 5).is_none());
        assert!(router.prepare_miss(&job, 0).unwrap().run(&mut || true).is_err());

        let producer = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"prefill","cursor":4}
{"event":"batch_end","op":"close"}
"#
            .as_slice();
            prepare(&mut stream, &key, false, 6, &mut Vec::new(), &mut events).unwrap();
        });
        let run = || {
            std::thread::scope(|scope| {
                let pending = scope.spawn(|| router.prepare_miss(&job, 1).unwrap().run(&mut || false));
                let until = Instant::now() + Duration::from_secs(3);
                loop {
                    if let Some(Control::Reserve { reply, .. }) = router.control() {
                        reply.send(Some(true)).unwrap();
                        break;
                    }
                    assert!(Instant::now() < until);
                    std::thread::sleep(Duration::from_millis(1));
                }
                pending.join().unwrap().unwrap()
            })
        };
        let ready = run().unwrap();
        producer.join().unwrap();
        assert_eq!(ready.prompt.as_ref().unwrap().ids(), &ids);
        assert_eq!(ready.fields["cache_control"].as_str(), Some("refresh"));
        assert!(ready.fields.contains_key("pd_ticket"));
        assert!(run().is_none());
        assert!(!job.payload.fields.contains_key("pd_ticket"));
        assert_eq!(job.payload.fields["cache_control"].as_str(), Some("auto"));

        let mut ineligible = local();
        let mut sampled = request;
        sampled.temperature = 0.5;
        router.dispatch(&mut ineligible, &ids, &sampled, &SubmitOptions::default(), &mut || false).unwrap();
        assert_eq!(ineligible.pd_threshold.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn completed_tail_counts_as_warm() {
        let router = Router::default();
        let (p, _) = Payload::prepare(Default::default(), &[1, 2, 3]);
        let job = SchedJob::with_prompt(super::super::job::JobParts::new(p.fields, 0.), p.prompt);
        router.remember(&job, &[4, 5]);
        assert_eq!(router.new_tokens(&[1, 2, 3, 4, 5, 6], None), 1);
        assert_eq!(router.new_tokens(&[1, 2, 3, 6], None), 1);
    }
    #[test]
    fn unauthenticated_peer_is_bounded() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let mut s = listener.accept().unwrap().0;
        let mut input = vec![];
        let start = Instant::now();
        assert!(prepare(
            &mut s,
            &hmac::Key::new(hmac::HMAC_SHA256, &[1; 32]),
            false,
            23552,
            &mut input,
            &mut "".as_bytes()
        )
        .is_err());
        assert!(input.is_empty() && start.elapsed() < Duration::from_secs(3));
    }
    #[test]
    fn cancelled_between_chunks_closes_the_engine_slot() {
        struct CancelOnOpen {
            bytes: Vec<u8>,
            client: TcpStream,
        }
        impl Write for CancelOnOpen {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.bytes.is_empty() {
                    self.client.shutdown(std::net::Shutdown::Both)?;
                }
                self.bytes.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let key = hmac::Key::new(hmac::HMAC_SHA256, &[1; 32]);
        let remote_key = key.clone();
        let mut client = TcpStream::connect(addr).unwrap();
        let mut producer = listener.accept().unwrap().0;
        let mut writer = CancelOnOpen { bytes: vec![], client: client.try_clone().unwrap() };
        let sender = std::thread::spawn(move || {
            let mut challenge = [0; 32];
            client.write_all(&challenge).unwrap();
            let mut nonce = [0; 32];
            client.read_exact(&mut nonce).unwrap();
            client.read_exact(&mut challenge).unwrap();
            client.write_all(&proof(&remote_key, b"consumer", &nonce, &[0; 32])).unwrap();
            client.write_all(&(VALID.len() as u32).to_be_bytes()).unwrap();
            client.write_all(&proof(&remote_key, b"prepare", &nonce, VALID)).unwrap();
            client.write_all(VALID).unwrap();
            let _ = client.read(&mut challenge);
        });
        let mut events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"close"}
"#
        .as_slice();
        assert!(prepare(&mut producer, &key, false, 23552, &mut writer, &mut events).is_err());
        drop(producer);
        sender.join().unwrap();
        let sent = String::from_utf8(writer.bytes).unwrap();
        assert!(sent.contains("open") && sent.contains("close") && !sent.contains("prefill"));
    }
    #[test]
    fn unavailable_producer_keeps_local_job_unless_client_left() {
        let socket = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = socket.local_addr().unwrap();
        drop(socket);
        let key = hmac::Key::new(hmac::HMAC_SHA256, &[1; 32]);
        let failed = dispatch_payload(VALID, addr, key, &mut || false);
        assert!(!use_remote(failed, &mut || false).unwrap());
        assert!(use_remote(Err(invalid()), &mut || true).is_err());
        assert!(use_remote(Ok(()), &mut || true).is_err());
    }
    #[test]
    fn failed_transfer_releases_once_and_next_request_succeeds() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let key = hmac::Key::new(hmac::HMAC_SHA256, &[1; 32]);
        let remote_key = key.clone();
        let server = std::thread::spawn(move || {
            let mut events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"error","request_id":1,"slot_generation":1,"recoverable":true,"error":"PD transfer failed"}
{"event":"batch_end","op":"prefill"}
{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"prefill","cursor":3}
{"event":"batch_end","op":"close"}
"#
            .as_slice();
            let mut input = Vec::new();
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let result = prepare(&mut stream, &remote_key, false, 23552, &mut input, &mut events);
                if attempt == 0 {
                    assert!(!fatal(&result.unwrap_err()));
                    assert!(!String::from_utf8_lossy(&input).contains("close"));
                } else {
                    result.unwrap()
                }
            }
            assert!(events.is_empty());
            let commands = String::from_utf8(input).unwrap();
            assert_eq!(commands.matches("close").count(), 1);
            assert_eq!(commands.matches("prefill").count(), 2);
        });
        let refused = dispatch_payload(VALID, addr, key.clone(), &mut || false);
        assert!(!use_remote(refused, &mut || false).unwrap());
        dispatch_payload(VALID, addr, key, &mut || false).unwrap();
        server.join().unwrap();
    }
    #[test]
    fn signed_control_drives_prefill_chunks_and_closes() {
        for case in ["ok", "bad key", "error", "identity"] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let server = std::thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut input = Vec::new();
                let step = if case == "error" {
                    r#"{"event":"error"}"#
                } else {
                    r#"{"event":"batch_end","op":"prefill","cursor":1}"#
                };
                let events = format!(
                    r#"{{"event":"opened","request_id":1}}
{{"event":"batch_end","op":"open"}}
{step}
{{"event":"batch_end","op":"prefill","cursor":3}}
{{"event":"batch_end","op":"close"}}
"#
                );
                let result = prepare(
                    &mut s,
                    &control_key(&[1; 32], &"a".repeat(64)).unwrap(),
                    false,
                    23552,
                    &mut input,
                    &mut events.as_bytes(),
                );
                assert_eq!(result.is_ok(), case == "ok");
                String::from_utf8(input).unwrap()
            });
            let key = control_key(
                &[if case == "bad key" { 0 } else { 1 }; 32],
                &if case == "identity" { "b" } else { "a" }.repeat(64),
            )
            .unwrap();
            let result = dispatch_payload(VALID, addr, key, &mut || false);
            assert_eq!(result.is_ok(), case == "ok");
            let sent = server.join().unwrap();
            if case == "bad key" || case == "identity" {
                assert!(sent.is_empty())
            } else {
                assert!(sent.lines().last().unwrap().contains("close"));
                assert_eq!(sent.matches("prefill").count(), if case == "ok" { 2 } else { 1 });
            }
        }
    }

    #[test]
    fn mtp_window_exceeded_routes_locally_and_producer_refuses_without_poisoning() {
        let mut router = Router::default();
        router.configure_mtp(true, &["--ctx".into(), "262144".into(), "--mtp-window".into(), "4096".into()], false);
        assert_eq!(router.mtp_rows, Some(37_120));

        let mut req = Request::new("chat", "pd", 128, 7);
        req.mtp_prefix = 0;
        assert_eq!(local_reason(&req, true, false, 40_000, router.mtp_rows), Some("mtp_window_exceeded"));
        assert_eq!(local_reason(&req, true, false, 37_120, router.mtp_rows), None);
        assert_eq!(local_reason(&req, true, false, 37_121, router.mtp_rows), Some("mtp_window_exceeded"));
        req.mtp_prefix = 4096;
        assert_eq!(local_reason(&req, true, false, 40_000, router.mtp_rows), None);
        req.spec = 0;
        req.mtp_prefix = 0;
        assert_eq!(local_reason(&req, true, false, 40_000, router.mtp_rows), None);

        // validate_payload rejects a 40K-token full-window speculative payload when mtp_rows == Some(37_120).
        let ids_40k = vec![1i64; 40_000];
        let fields_full = crate::dict! {
            "spec" => 7i64,
            "max_tokens" => 128i64,
            "draft_head" => "64k",
            "draft_q" => 0.3,
            "draft_adapt" => 0i64,
            "mtp_prefix" => 0i64,
            "cache_control" => "auto",
            "pd_ticket" => "a".repeat(64)
        };
        let (src_full, _) = prepare_source(&fields_full, &ids_40k, 7);
        let payload_full = src_full.prompt.as_ref().unwrap().line();
        assert!(validate_payload(payload_full, true, Some(37_120)).is_err());
        assert_eq!(validate_payload(payload_full, true, Some(40_000)).unwrap(), 40_000);

        let mut fields_bounded = fields_full.clone();
        fields_bounded.insert("mtp_prefix".into(), Value::Int(4096));
        let (src_bounded, _) = prepare_source(&fields_bounded, &ids_40k, 7);
        let payload_bounded = src_bounded.prompt.as_ref().unwrap().line();
        assert_eq!(validate_payload(payload_bounded, true, Some(37_120)).unwrap(), 40_000);

        // Producer rejects oversized mtp_prefix=0 payload with non-fatal REFUSED before opening the engine,
        // so the follow-up valid request succeeds cleanly on the same engine stream.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let key = hmac::Key::new(hmac::HMAC_SHA256, &[7; 32]);
        let server_key = key.clone();
        let server = std::thread::spawn(move || {
            let mut events = br#"{"event":"opened","request_id":1}
{"event":"batch_end","op":"open"}
{"event":"batch_end","op":"prefill","cursor":3}
{"event":"batch_end","op":"close"}
"#
            .as_slice();
            let mut input = Vec::new();
            let (mut s1, _) = listener.accept().unwrap();
            let r1 = prepare_mode_with_mtp(
                &mut s1,
                (&server_key, Transport::Tcp),
                (true, Some(37_120)),
                65_536,
                &mut input,
                &mut events,
            );
            assert!(!fatal(&r1.unwrap_err()));
            assert!(input.is_empty(), "oversized MTP warmup must be rejected before open");

            let (mut s2, _) = listener.accept().unwrap();
            prepare_mode_with_mtp(
                &mut s2,
                (&server_key, Transport::Tcp),
                (true, Some(37_120)),
                65_536,
                &mut input,
                &mut events,
            )
            .unwrap();
            assert!(String::from_utf8_lossy(&input).contains("close"));
        });
        let r1 = dispatch_payload(payload_full.as_bytes(), addr, key.clone(), &mut || false);
        assert!(!use_remote(r1, &mut || false).unwrap());
        dispatch_payload(VALID, addr, key, &mut || false).unwrap();
        server.join().unwrap();
    }
}
