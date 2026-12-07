"""tests/e1_listener.rs: address_key and Unkeyed of server/http.py."""
from gen import RustFile, rs_str
from server import http as H

F = RustFile("e1_listener", """
E1 mirror tests of server/http.py address_key and Unkeyed (rust/crucible-server/src/listener.rs). Python originals:
tests/test_sec_server.py and tests/test_sec_delta_server.py (the unit tests of the registry). The Rust Unkeyed reads
the clock itself (no now argument) and holds real streams, so the tests use loopback sockets, short grace times
(tunables::apply, as the Python tests patch UNKEYED_GRACE_SECONDS) and real waits. Expected address keys are the
Python outputs (e1gen/gen_listener.py).
""", uses=["crucible_server::listener::{address_key, Unkeyed}", "crucible_server::{tunables, Dict, Value}",
           "std::net::{TcpListener, TcpStream}", "std::sync::{Arc, Mutex}", "std::time::Duration"], helpers="""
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
""")

t = F.test("sec_delta_an_ipv6_64_is_one_address", "tests/test_sec_delta_server.py::RoomTest::test_an_ipv6_64_is_one_address")
key = H.address_key
for a, b, same in (("2001:db8:1:2::1", "2001:db8:1:2:ffff:ffff:ffff:ffff", True), ("2001:db8:1:2::1", "2001:db8:1:3::1", False),
                   ("::ffff:192.0.2.7", "192.0.2.7", True), ("fe80::1%eth0", "fe80::2", True)):
    assert (key(a) == key(b)) == same
    t.raw(f"assert_{'eq' if same else 'ne'}!(address_key(Some({rs_str(a)})), address_key(Some({rs_str(b)})));")
assert key(None) is None
t.raw('// Python: address_key(None) is None. Rust gives the text "None": a map key only, no IP text can equal it.')
t.raw('assert_eq!(address_key(None), "None");')
t.raw("""let _guard = patched(16, 2.0);
let (mut conns, u) = (Conns::new(), Unkeyed::default());
for i in 0..4 {
    let s = conns.open(&format!("c{i}"));
    assert!(u.add(i, &s, Some(&format!("2001:db8:1:2::{}", i + 1))).is_empty());
}
let victim = u.for_room().expect("four addresses of one /64 are a crowd");
assert_eq!(conns.name(&victim), "c0");
restore();""")

t = F.test("address_key_python_text", "server/http.py address_key: the key text of each address form (the Python output, e1gen/gen_listener.py)")
t.raw("let mut diffs: Vec<String> = vec![];")
for a in ("127.0.0.1", "192.0.2.7", "::1", "::ffff:192.0.2.7", "::ffff:c000:207", "2001:db8:1:2::1", "2001:DB8:1:2::1",
          "2001:db8:0:0:1:0:0:1", "2001:0db8:0001:0002:0003:0004:0005:0006", "fe80::1%eth0", "fe80::1%", "1.2.3.4%x",
          "::", "::1.2.3.4", "::1:2:3:4", "2001:db8::", "0:0:0:0:0:0:0:1", "1:0:0:2::", "1::2:0:0:3",
          "192.0.2.07", "192.0.2.256", "localhost", "", "[::1]", " 127.0.0.1", "::ffff:0.0.0.0", "64:ff9b::192.0.2.1",
          "2002::1", "ff02::1", "1:2:3:4:5:6:7:8", "abcd:ef01:2345:6789:abcd:ef01:2345:6789"):
    expected = key(a)
    t.raw(f"let got = address_key(Some({rs_str(a)}));")
    t.raw(f"if got.as_str() != {rs_str(expected)} {{ diffs.push(format!(\"{{:?}}: Rust {{got:?}} != Python {{:?}}\", {rs_str(a)}, {rs_str(expected)})); }}")
t.raw('assert!(diffs.is_empty(), "{}", diffs.join("\\n"));')

t = F.test("sec_server_the_registry_of_connections_without_a_key",
           "tests/test_sec_server.py::KeyedFloodTest::test_the_registry_of_connections_without_a_key (grace 1.0 s and the times 0 to 5.2 s become 0.2 s and real waits)")
t.raw("""let _guard = patched(2, 0.2);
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
assert_eq!(names(u.for_room()).as_deref(), Some("a3"), "a full pool closes the oldest connection of the busiest address");
assert_eq!(names(u.for_room()).as_deref(), Some("a5"));
assert_eq!(names(u.for_room()).as_deref(), Some("b1"));
assert!(u.for_room().is_none());
restore();""")

t = F.test("sec_delta_a_pool_of_young_connections_from_many_addresses_gives_no_victim",
           "tests/test_sec_delta_server.py::RoomTest::test_a_pool_of_young_connections_from_many_addresses_gives_no_victim")
t.raw("""let _guard = patched(16, 0.3);
let (mut conns, u) = (Conns::new(), Unkeyed::default());
for i in 0..6 {
    let s = conns.open(&format!("c{i}"));
    assert!(u.add(i, &s, Some(&format!("192.0.2.{i}"))).is_empty());
    sleep(0.01);
}
assert!(u.for_room().is_none(), "a connection younger than the grace time was taken");
sleep(0.3);
assert_eq!(u.for_room().map(|s| conns.name(&s)).as_deref(), Some("c0"), "the oldest one that passed the grace time");
restore();""")

t = F.test("sec_delta_a_crowd_at_one_address_gives_up_its_oldest_connection_at_any_age",
           "tests/test_sec_delta_server.py::RoomTest::test_a_crowd_at_one_address_gives_up_its_oldest_connection_at_any_age")
t.raw("""let _guard = patched(16, 2.0);
let (mut conns, u) = (Conns::new(), Unkeyed::default());
for (i, (name, address)) in [("a1", "192.0.2.1"), ("a2", "192.0.2.1"), ("b1", "192.0.2.2")].into_iter().enumerate() {
    let s = conns.open(name);
    assert!(u.add(i as u64, &s, Some(address)).is_empty());
}
assert_eq!(u.for_room().map(|s| conns.name(&s)).as_deref(), Some("a1"));
restore();""")
F.write()
