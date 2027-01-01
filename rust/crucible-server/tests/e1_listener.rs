//! E1 mirror tests of server/http.py address_key and Unkeyed (rust/crucible-server/src/listener.rs). Python originals:
//! tests/test_sec_server.py and tests/test_sec_delta_server.py (the unit tests of the registry). The Rust Unkeyed reads
//! the clock itself (no now argument) and holds real streams, so the tests use loopback sockets, short grace times
//! (tunables::apply, as the Python tests patch UNKEYED_GRACE_SECONDS) and real waits. Expected address keys are the
//! Python outputs (e1gen/gen_listener.py).
mod e1_common;
use crucible_server::listener::{address_key, Unkeyed};
use crucible_server::{tunables, Dict, Value};
#[allow(unused_imports)]
use e1_common::*;
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The tunables are process-wide: one test at a time changes them.
static TUNABLES: Mutex<()> = Mutex::new(());

fn patched(per_address: i64, grace: f64) -> std::sync::MutexGuard<'static, ()> {
    let guard = TUNABLES.lock().unwrap_or_else(|e| e.into_inner());
    let mut d = Dict::new();
    d.insert("UNKEYED_PER_ADDRESS".into(), Value::Int(per_address));
    d.insert("UNKEYED_GRACE_SECONDS".into(), Value::Float(grace));
    tunables::apply(&d).unwrap();
    guard
}

fn restore() {
    let mut d = Dict::new();
    d.insert("UNKEYED_PER_ADDRESS".into(), Value::Int(tunables::DEFAULT.unkeyed_per_address as i64));
    d.insert("UNKEYED_GRACE_SECONDS".into(), Value::Float(tunables::DEFAULT.unkeyed_grace_seconds));
    tunables::apply(&d).unwrap();
}

/// Named loopback connections (the Python tests use names for connections).
struct Conns {
    _listener: TcpListener,
    names: Vec<(String, Arc<TcpStream>)>,
}

impl Conns {
    fn new() -> Conns {
        Conns { _listener: TcpListener::bind("127.0.0.1:0").unwrap(), names: vec![] }
    }
    fn open(&mut self, name: &str) -> Arc<TcpStream> {
        let s = Arc::new(TcpStream::connect(self._listener.local_addr().unwrap()).unwrap());
        self.names.push((name.to_string(), s.clone()));
        s
    }
    fn name(&self, s: &Arc<TcpStream>) -> String {
        let port = s.local_addr().unwrap().port();
        self.names.iter().find(|(_, x)| x.local_addr().unwrap().port() == port).unwrap().0.clone()
    }
    fn names(&self, list: &[Arc<TcpStream>]) -> Vec<String> {
        list.iter().map(|s| self.name(s)).collect()
    }
}

fn sleep(seconds: f64) {
    std::thread::sleep(Duration::from_secs_f64(seconds));
}

/// Both directions of the socket are shut down.
fn is_cut(stream: &TcpStream) -> bool {
    let mut item = libc::pollfd { fd: stream.as_raw_fd(), events: 0, revents: 0 };
    // SAFETY: one valid pollfd for a live socket.
    unsafe { libc::poll(&mut item, 1, 0) };
    item.revents & libc::POLLHUP != 0
}

/// The thread of a victim can pass the key check after its entry went. Its socket must be cut by then, or the late
/// shutdown ends a request with a good key.
#[test]
fn a_connection_without_an_entry_is_cut_or_has_its_key() {
    let _guard = patched(1, 0.0);
    let (mut conns, u) = (Conns::new(), Unkeyed::default());
    let [old, new, keyed] = ["old", "new", "keyed"].map(|name| conns.open(name));
    assert!(u.add(1, &old, Some("192.0.2.1")).is_empty());
    let dropped = u.add(2, &new, Some("192.0.2.1"));
    assert_eq!(conns.names(&dropped), ["old"]);
    assert!(is_cut(&old), "the address limit takes the entry and cuts the socket in one step");
    assert!(u.add(3, &keyed, Some("192.0.2.2")).is_empty());
    u.keyed(3);
    assert!(!is_cut(&new));
    assert_eq!(u.for_room().map(|s| conns.name(&s)).as_deref(), Some("new"));
    assert!(is_cut(&new), "an eviction takes the entry and cuts the socket in one step");
    assert!(u.for_room().is_none() && !is_cut(&keyed), "a connection with its key is no victim");
    restore();
}

/// tests/test_sec_delta_server.py::RoomTest::test_an_ipv6_64_is_one_address
#[test]
fn sec_delta_an_ipv6_64_is_one_address() {
    assert_eq!(address_key(Some("2001:db8:1:2::1")), address_key(Some("2001:db8:1:2:ffff:ffff:ffff:ffff")));
    assert_ne!(address_key(Some("2001:db8:1:2::1")), address_key(Some("2001:db8:1:3::1")));
    assert_eq!(address_key(Some("::ffff:192.0.2.7")), address_key(Some("192.0.2.7")));
    assert_eq!(address_key(Some("fe80::1%eth0")), address_key(Some("fe80::2")));
    // Python: address_key(None) is None. Rust gives the text "None": a map key only, no IP text can equal it.
    assert_eq!(address_key(None), "None");
    let _guard = patched(16, 2.0);
    let (mut conns, u) = (Conns::new(), Unkeyed::default());
    for i in 0..4 {
        let s = conns.open(&format!("c{i}"));
        assert!(u.add(i, &s, Some(&format!("2001:db8:1:2::{}", i + 1))).is_empty());
    }
    let victim = u.for_room().expect("four addresses of one /64 are a crowd");
    assert_eq!(conns.name(&victim), "c0");
    restore();
}

/// server/http.py address_key: the key text of each address form (the Python output, e1gen/gen_listener.py)
#[test]
fn address_key_python_text() {
    let mut diffs: Vec<String> = vec![];
    let got = address_key(Some("127.0.0.1"));
    if got.as_str() != "127.0.0.1" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "127.0.0.1", "127.0.0.1"));
    }
    let got = address_key(Some("192.0.2.7"));
    if got.as_str() != "192.0.2.7" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "192.0.2.7", "192.0.2.7"));
    }
    let got = address_key(Some("::1"));
    if got.as_str() != "::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "::1", "::/64"));
    }
    let got = address_key(Some("::ffff:192.0.2.7"));
    if got.as_str() != "192.0.2.7" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "::ffff:192.0.2.7", "192.0.2.7"));
    }
    let got = address_key(Some("::ffff:c000:207"));
    if got.as_str() != "192.0.2.7" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "::ffff:c000:207", "192.0.2.7"));
    }
    let got = address_key(Some("2001:db8:1:2::1"));
    if got.as_str() != "2001:db8:1:2::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "2001:db8:1:2::1", "2001:db8:1:2::/64"));
    }
    let got = address_key(Some("2001:DB8:1:2::1"));
    if got.as_str() != "2001:db8:1:2::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "2001:DB8:1:2::1", "2001:db8:1:2::/64"));
    }
    let got = address_key(Some("2001:db8:0:0:1:0:0:1"));
    if got.as_str() != "2001:db8::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "2001:db8:0:0:1:0:0:1", "2001:db8::/64"));
    }
    let got = address_key(Some("2001:0db8:0001:0002:0003:0004:0005:0006"));
    if got.as_str() != "2001:db8:1:2::/64" {
        diffs.push(format!(
            "{:?}: Rust {got:?} != Python {:?}",
            "2001:0db8:0001:0002:0003:0004:0005:0006", "2001:db8:1:2::/64"
        ));
    }
    let got = address_key(Some("fe80::1%eth0"));
    if got.as_str() != "fe80::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "fe80::1%eth0", "fe80::/64"));
    }
    let got = address_key(Some("fe80::1%"));
    if got.as_str() != "fe80::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "fe80::1%", "fe80::/64"));
    }
    let got = address_key(Some("1.2.3.4%x"));
    if got.as_str() != "1.2.3.4" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "1.2.3.4%x", "1.2.3.4"));
    }
    let got = address_key(Some("::"));
    if got.as_str() != "::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "::", "::/64"));
    }
    let got = address_key(Some("::1.2.3.4"));
    if got.as_str() != "::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "::1.2.3.4", "::/64"));
    }
    let got = address_key(Some("::1:2:3:4"));
    if got.as_str() != "::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "::1:2:3:4", "::/64"));
    }
    let got = address_key(Some("2001:db8::"));
    if got.as_str() != "2001:db8::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "2001:db8::", "2001:db8::/64"));
    }
    let got = address_key(Some("0:0:0:0:0:0:0:1"));
    if got.as_str() != "::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "0:0:0:0:0:0:0:1", "::/64"));
    }
    let got = address_key(Some("1:0:0:2::"));
    if got.as_str() != "1:0:0:2::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "1:0:0:2::", "1:0:0:2::/64"));
    }
    let got = address_key(Some("1::2:0:0:3"));
    if got.as_str() != "1::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "1::2:0:0:3", "1::/64"));
    }
    let got = address_key(Some("192.0.2.07"));
    if got.as_str() != "192.0.2.07" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "192.0.2.07", "192.0.2.07"));
    }
    let got = address_key(Some("192.0.2.256"));
    if got.as_str() != "192.0.2.256" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "192.0.2.256", "192.0.2.256"));
    }
    let got = address_key(Some("localhost"));
    if got.as_str() != "localhost" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "localhost", "localhost"));
    }
    let got = address_key(Some(""));
    if got.as_str() != "" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "", ""));
    }
    let got = address_key(Some("[::1]"));
    if got.as_str() != "[::1]" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "[::1]", "[::1]"));
    }
    let got = address_key(Some(" 127.0.0.1"));
    if got.as_str() != " 127.0.0.1" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", " 127.0.0.1", " 127.0.0.1"));
    }
    let got = address_key(Some("::ffff:0.0.0.0"));
    if got.as_str() != "0.0.0.0" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "::ffff:0.0.0.0", "0.0.0.0"));
    }
    let got = address_key(Some("64:ff9b::192.0.2.1"));
    if got.as_str() != "64:ff9b::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "64:ff9b::192.0.2.1", "64:ff9b::/64"));
    }
    let got = address_key(Some("2002::1"));
    if got.as_str() != "2002::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "2002::1", "2002::/64"));
    }
    let got = address_key(Some("ff02::1"));
    if got.as_str() != "ff02::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "ff02::1", "ff02::/64"));
    }
    let got = address_key(Some("1:2:3:4:5:6:7:8"));
    if got.as_str() != "1:2:3:4::/64" {
        diffs.push(format!("{:?}: Rust {got:?} != Python {:?}", "1:2:3:4:5:6:7:8", "1:2:3:4::/64"));
    }
    let got = address_key(Some("abcd:ef01:2345:6789:abcd:ef01:2345:6789"));
    if got.as_str() != "abcd:ef01:2345:6789::/64" {
        diffs.push(format!(
            "{:?}: Rust {got:?} != Python {:?}",
            "abcd:ef01:2345:6789:abcd:ef01:2345:6789", "abcd:ef01:2345:6789::/64"
        ));
    }
    assert!(diffs.is_empty(), "{}", diffs.join("\n"));
}

/// tests/test_sec_server.py::KeyedFloodTest::test_the_registry_of_connections_without_a_key (grace 1.0 s and the times 0 to 5.2 s become 0.2 s and real waits)
#[test]
fn sec_server_the_registry_of_connections_without_a_key() {
    let _guard = patched(2, 0.2);
    let (mut conns, u) = (Conns::new(), Unkeyed::default());
    let mut id = 0;
    let mut add = |conns: &mut Conns, name: &str, address: &str| {
        id += 1;
        let s = conns.open(name);
        let dropped = u.add(id, &s, Some(address));
        (id, conns.names(&dropped))
    };
    for name in ["a1", "a2", "a3"] {
        assert_eq!(add(&mut conns, name, "A").1, Vec::<String>::new(), "young connections are not counted");
    }
    sleep(0.3);
    let (a4, dropped) = add(&mut conns, "a4", "A");
    assert_eq!(dropped, ["a1", "a2"], "the oldest connections above the limit go");
    assert_eq!(add(&mut conns, "a5", "A").1, Vec::<String>::new());
    assert_eq!(add(&mut conns, "b1", "B").1, Vec::<String>::new(), "another address is not touched");
    u.keyed(a4);
    // Python's for_room() reads the real clock, which is far past the fake arrival times: every connection is old.
    sleep(0.3);
    let names = |s: Option<Arc<TcpStream>>| s.map(|s| conns.name(&s));
    assert_eq!(
        names(u.for_room()).as_deref(),
        Some("a3"),
        "a full pool closes the oldest connection of the busiest address"
    );
    assert_eq!(names(u.for_room()).as_deref(), Some("a5"));
    assert_eq!(names(u.for_room()).as_deref(), Some("b1"));
    assert!(u.for_room().is_none());
    restore();
}

/// tests/test_sec_delta_server.py::RoomTest::test_a_pool_of_young_connections_from_many_addresses_gives_no_victim
#[test]
fn sec_delta_a_pool_of_young_connections_from_many_addresses_gives_no_victim() {
    let _guard = patched(16, 0.3);
    let (mut conns, u) = (Conns::new(), Unkeyed::default());
    for i in 0..6 {
        let s = conns.open(&format!("c{i}"));
        assert!(u.add(i, &s, Some(&format!("192.0.2.{i}"))).is_empty());
        sleep(0.01);
    }
    assert!(u.for_room().is_none(), "a connection younger than the grace time was taken");
    sleep(0.3);
    assert_eq!(
        u.for_room().map(|s| conns.name(&s)).as_deref(),
        Some("c0"),
        "the oldest one that passed the grace time"
    );
    restore();
}

/// tests/test_sec_delta_server.py::RoomTest::test_a_crowd_at_one_address_gives_up_its_oldest_connection_at_any_age
#[test]
fn sec_delta_a_crowd_at_one_address_gives_up_its_oldest_connection_at_any_age() {
    let _guard = patched(16, 2.0);
    let (mut conns, u) = (Conns::new(), Unkeyed::default());
    for (i, (name, address)) in [("a1", "192.0.2.1"), ("a2", "192.0.2.1"), ("b1", "192.0.2.2")].into_iter().enumerate()
    {
        let s = conns.open(name);
        assert!(u.add(i as u64, &s, Some(address)).is_empty());
    }
    assert_eq!(u.for_room().map(|s| conns.name(&s)).as_deref(), Some("a1"));
    restore();
}
