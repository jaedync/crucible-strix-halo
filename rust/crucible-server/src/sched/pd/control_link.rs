//! The start of a control connection: the bound connect of the decoder, and the handshake of the producer. A host
//! without the key can connect to the producer, so its side must not hold the serial control loop or fill the log.
use super::{bad, proof, random, receive, send, verify, Config, Transport};
use ring::hmac;
use std::{
    fmt::Display,
    io,
    net::{IpAddr, SocketAddr, TcpListener, TcpStream},
    os::fd::{AsRawFd, FromRawFd, RawFd},
    time::{Duration, Instant},
};

const HANDSHAKE_LIMIT: Duration = Duration::from_millis(500);
// A connection with no complete proof keeps its turn for this time when another connection waits. The consumer sends
// its challenge right after the connect, so it does not need more.
const TURN: Duration = Duration::from_millis(100);
const LOG_INTERVAL: Duration = Duration::from_secs(5);

// The address selected by the kernel for an unbound TCP connection need
// not be the configured first rail. Bind before connecting so an otherwise
// valid link is not rejected by the producer's source-address check.
pub(super) fn connect_bound(addr: SocketAddr, bind: std::net::Ipv4Addr, timeout: Duration) -> io::Result<TcpStream> {
    fn endpoint(ip: std::net::Ipv4Addr, port: u16) -> libc::sockaddr_in {
        libc::sockaddr_in {
            sin_family: libc::AF_INET as _,
            sin_port: port.to_be(),
            sin_addr: libc::in_addr { s_addr: u32::from_ne_bytes(ip.octets()) },
            sin_zero: [0; 8],
        }
    }
    let SocketAddr::V4(target) = addr else { return Err(bad("PD control needs IPv4")) };
    let start = Instant::now();
    // SAFETY: socket returns a fresh descriptor or -1. The stream takes
    // sole ownership immediately so all error paths close it.
    let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd is a newly owned TCP socket as checked above.
    let stream = unsafe { TcpStream::from_raw_fd(fd) };
    let local = endpoint(bind, 0);
    let remote = endpoint(*target.ip(), target.port());
    let size = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
    // SAFETY: both initialized IPv4 addresses and the socket live through each call.
    if unsafe { libc::bind(fd, std::ptr::from_ref(&local).cast(), size) } < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: remote has exactly size bytes of sockaddr_in storage.
    if unsafe { libc::connect(fd, std::ptr::from_ref(&remote).cast(), size) } < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINPROGRESS) {
            return Err(err);
        }
        let mut poll = libc::pollfd { fd, events: libc::POLLOUT, revents: 0 };
        loop {
            let remain = timeout.checked_sub(start.elapsed()).ok_or(io::ErrorKind::TimedOut)?;
            let millis = remain.as_millis().clamp(1, i32::MAX as u128) as i32;
            // SAFETY: one initialized pollfd is borrowed for the duration of poll.
            match unsafe { libc::poll(&mut poll, 1, millis) } {
                -1 => {
                    let e = io::Error::last_os_error();
                    if e.kind() != io::ErrorKind::Interrupted {
                        return Err(e);
                    }
                }
                0 => return Err(io::ErrorKind::TimedOut.into()),
                _ => {
                    if let Some(e) = stream.take_error()? {
                        return Err(e);
                    }
                    break;
                }
            }
        }
    }
    stream.set_nonblocking(false)?;
    Ok(stream)
}

/// Writes at most one line in each interval, with the number of refusals that it did not write.
#[derive(Default)]
struct RefusalLog {
    next: Option<Instant>,
    hidden: u64,
}
impl RefusalLog {
    fn admit(&mut self, now: Instant) -> Option<u64> {
        if self.next.is_some_and(|next| now < next) {
            self.hidden += 1;
            return None;
        }
        self.next = Some(now + LOG_INTERVAL);
        Some(std::mem::take(&mut self.hidden))
    }
    fn refuse(&mut self, peer: SocketAddr, reason: impl Display) {
        if let Some(hidden) = self.admit(Instant::now()) {
            eprintln!("pd_producer rejected control peer {peer}: {reason} (hidden since the last line: {hidden})");
        }
    }
}

/// Lets only the authenticated consumer reach the engine. Other hosts have their own log limit, so a noisy one does
/// not hide a wrong key on the consumer.
#[derive(Default)]
pub(super) struct ControlGate {
    strangers: RefusalLog,
    consumer: RefusalLog,
}
impl ControlGate {
    /// The nonce of the authenticated connection, or None when the caller must close it.
    pub(super) fn admit(
        &mut self,
        listener: &TcpListener,
        (stream, peer): (&mut TcpStream, SocketAddr),
        config: &Config,
    ) -> Option<[u8; 32]> {
        // accept already supplied the address. A reset in the accept queue can make getpeername fail before the
        // first read.
        if peer.ip() != IpAddr::V4(config.peer) {
            self.strangers.refuse(peer, "the address is not the configured peer");
            return None;
        }
        stream
            .set_nonblocking(false)
            .and_then(|()| authenticate(stream, (&config.key, config.transport), || readable(listener.as_raw_fd())))
            .map_err(|error| self.consumer.refuse(peer, error))
            .ok()
    }
}

// A stream has bytes or its end, or a listener has a connection that waits.
fn readable(fd: RawFd) -> bool {
    let mut p = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    // SAFETY: p is one writable pollfd. The callers own the descriptor for the length of the call.
    unsafe { libc::poll(&mut p, 1, 0) > 0 }
}

/// Each side proves that it has the key. Returns the nonce that binds the request to this connection.
pub(super) fn authenticate(
    s: &mut TcpStream,
    (key, transport): (&hmac::Key, Transport),
    mut other_waits: impl FnMut() -> bool,
) -> io::Result<[u8; 32]> {
    let start = Instant::now();
    let until = start + HANDSHAKE_LIMIT;
    let own = s.as_raw_fd();
    // Bytes that already arrived always count, also when this thread was late.
    let mut turn_over = || start.elapsed() >= TURN && other_waits() && !readable(own);
    let mut exchange = || {
        s.set_nodelay(true)?;
        let mut challenge = [0; 32];
        receive(s, &mut challenge, until, &mut turn_over)?;
        let nonce = random()?;
        let answer = [nonce.as_slice(), &proof(key, transport.label(), &nonce, &challenge)].concat();
        send(s, &answer, until, &mut || false)?; // a new connection has space for 64 bytes
        let mut client_proof = [0; 32];
        receive(s, &mut client_proof, until, &mut turn_over)?;
        if !verify(key, transport.consumer_label(), &nonce, &challenge, &client_proof) {
            return Err(bad("PD consumer authentication failed"));
        }
        Ok(nonce)
    };
    exchange().map_err(|error: io::Error| match error.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::ConnectionAborted => {
            io::Error::new(error.kind(), "PD consumer sent no complete handshake")
        }
        _ => error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn a_noisy_host_gets_one_line_in_each_interval_with_the_hidden_count() {
        let start = Instant::now();
        let mut log = RefusalLog::default();
        let lines: Vec<_> = (0..12_000).filter_map(|ms| log.admit(start + Duration::from_millis(ms))).collect();
        assert_eq!(lines, [0, 4999, 4999]);
        assert_eq!(log.hidden, 1999);
        // The first refusal after a quiet time shows at once.
        assert_eq!(log.admit(start + Duration::from_secs(60)), Some(1999));
    }

    #[test]
    fn a_silent_connection_keeps_its_turn_only_while_no_other_waits() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let _silent = TcpStream::connect(addr).unwrap();
        let mut stream = listener.accept().unwrap().0;
        let key = hmac::Key::new(hmac::HMAC_SHA256, &[1; 32]);
        let mut run =
            |waits: &dyn Fn() -> bool| authenticate(&mut stream, (&key, Transport::Tcp), waits).unwrap_err().kind();
        assert_eq!(run(&|| readable(listener.as_raw_fd())), io::ErrorKind::TimedOut);
        let _next = TcpStream::connect(addr).unwrap();
        assert_eq!(run(&|| readable(listener.as_raw_fd())), io::ErrorKind::ConnectionAborted);
    }

    #[test]
    fn a_challenge_that_arrived_at_the_end_of_the_turn_gets_its_answer() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let mut stream = listener.accept().unwrap().0;
        let key = hmac::Key::new(hmac::HMAC_SHA256, &[1; 32]);
        let mut challenge = Some([7; 32]);
        // Another connection always waits. The challenge comes just before the check of the turn.
        let waits = || {
            if let Some(bytes) = challenge.take() {
                client.write_all(&bytes).unwrap();
            }
            true
        };
        let error = authenticate(&mut stream, (&key, Transport::Tcp), waits).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::ConnectionAborted);
        drop(stream);
        let mut answer = Vec::new();
        client.read_to_end(&mut answer).unwrap();
        assert_eq!(answer.len(), 64);
    }
}
