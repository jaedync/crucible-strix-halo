//! server/api_key.py: the API key file, the key gate of the native server, and the bind rule.
//!
//! The key lives in a file that only the server user can read. The server reads it once at start, keeps only its
//! sha256 digest and drops the text. Errors name the file or the rule, never a key or a header value.
use super::ip::{ip_address, Ip};
use crate::conn::Headers;
use crate::error::ApiError;
use sha2::{Digest, Sha256};
use std::ffi::CString;
use std::fs::File;
use std::io::{self, Read};
use std::os::fd::FromRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;

pub const MAX_FILE_BYTES: usize = 1024;
/// EXIT_BAD_KEY_FILE: EX_CONFIG, a setting is wrong. The service unit does not restart on it.
pub const EXIT_BAD_KEY_FILE: i32 = 78;
pub const AUTH_TEXT: &str = "A valid API key is required. Send it as Authorization: Bearer <key> or x-api-key: <key>.";
pub const DUPLICATE_TEXT: &str = "Send each of the Authorization and x-api-key headers at most once.";
pub const KEY_RULE: &str = "It must hold one key of 32 to 256 characters (A-Z a-z 0-9 . _ ~ + / = -) and a new line. \
Make a new one with: ./crucible api-key --force (add --path PATH for another file)";
/// CONTAINER_SWITCH
pub const CONTAINER_SWITCH: &str = "CRUCIBLE_CONTAINER_OPEN_BIND";
/// CONTAINER_MARKERS (the tests patch the Python tuple; the RPC startup reads it there)
pub const CONTAINER_MARKERS: [&str; 2] = ["/.dockerenv", "/run/.containerenv"];
/// PRIVATE_NETWORKS: explicit local networks, not ipaddress.is_private.
pub const PRIVATE_NETWORKS: [&str; 6] =
    ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "fc00::/7", "fe80::/10"];

/// os.strerror
pub fn strerror(errno: i32) -> String {
    let text = io::Error::from_raw_os_error(errno).to_string();
    text.strip_suffix(&format!(" (os error {errno})")).unwrap_or(&text).to_owned()
}

fn read_error(shown: &str, error: io::Error) -> String {
    let reason = error.raw_os_error().map(strerror).unwrap_or_else(|| error.to_string());
    format!("Cannot read the API key file {shown}: {reason}.")
}

struct Scrub<'a>(&'a mut Vec<u8>);

impl Drop for Scrub<'_> {
    fn drop(&mut self) {
        for byte in self.0.iter_mut() {
            // SAFETY: each byte is exclusively borrowed. Volatile writes survive dead-store elimination.
            unsafe { std::ptr::write_volatile(byte, 0) };
        }
    }
}

/// KEY_PATTERN [A-Za-z0-9._~+/=-]{32,256}
fn key_ok(text: &str) -> bool {
    (32..=256).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_alphanumeric() || b"._~+/=-".contains(&b))
}

/// read_key: the key text of a key file, or the KeyFileError text.
pub fn read_key(path: &std::path::Path, uid: u32) -> Result<String, String> {
    read_key_at(libc::AT_FDCWD, path.as_os_str(), path, uid)
}

/// read_key of the file NAME in the open folder DIR. SHOWN is its path in the messages. With an open folder, a change of
/// a parent folder cannot lead to another file.
pub fn read_key_at(
    dir: std::os::fd::RawFd,
    name: &std::ffi::OsStr,
    shown: &std::path::Path,
    uid: u32,
) -> Result<String, String> {
    let shown = shown.to_string_lossy().to_string();
    let c = CString::new(name.as_bytes())
        .map_err(|_| format!("Cannot open the API key file {shown}: embedded null byte."))?;
    // O_NOFOLLOW: a link is refused. O_NONBLOCK: a FIFO does not block the open. The checks use the open descriptor.
    let flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    // SAFETY: a valid C string; the descriptor is closed below on every path.
    let fd = unsafe { libc::openat(dir, c.as_ptr(), flags) };
    if fd < 0 {
        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if errno == libc::ELOOP {
            return Err(format!("The API key file {shown} is a symbolic link. Use the file itself."));
        }
        return Err(format!("Cannot open the API key file {shown}: {}.", strerror(errno)));
    }
    // SAFETY: openat returned a fresh descriptor. File closes it on all return paths.
    let file = unsafe { File::from_raw_fd(fd) };
    let info = file.metadata().map_err(|e| read_error(&shown, e))?;
    if !info.is_file() {
        return Err(format!("The API key file {shown} is not a regular file."));
    }
    if info.uid() != uid {
        return Err(format!(
            "The owner of the API key file {shown} is not the user that runs the server. Make the file again as that user."
        ));
    }
    if info.mode() & 0o077 != 0 {
        return Err(format!("The API key file {shown} can be read by other users. Run: chmod 600 {shown}"));
    }
    if info.len() > MAX_FILE_BYTES as u64 {
        return Err(format!("The API key file {shown} is larger than {MAX_FILE_BYTES} bytes. {KEY_RULE}"));
    }
    read_key_text(file, &shown)
}

fn read_key_text(reader: impl Read, shown: &str) -> Result<String, String> {
    // Reserve the full bound so the allocation never moves while it contains key material.
    let mut buf = Vec::with_capacity(MAX_FILE_BYTES + 1);
    let raw = Scrub(&mut buf);
    reader.take(MAX_FILE_BYTES as u64 + 1).read_to_end(raw.0).map_err(|e| read_error(shown, e))?;
    if raw.0.len() > MAX_FILE_BYTES {
        return Err(format!("The API key file {shown} is larger than {MAX_FILE_BYTES} bytes. {KEY_RULE}"));
    }
    let text = std::str::from_utf8(raw.0)
        .unwrap_or_default()
        .trim_matches(|c: char| c.is_ascii_whitespace() || ('\x1c'..='\x1f').contains(&c) || c == '\x0b');
    if !key_ok(text) {
        return Err(format!("The API key file {shown} does not hold a valid key. {KEY_RULE}"));
    }
    Ok(text.to_owned())
}

/// digest_of: sha256 of a key or a header value (UTF-8).
pub fn digest_of(text: &str) -> [u8; 32] {
    Sha256::digest(text.as_bytes()).into()
}

/// load_digest: the sha256 digest of the key in the file. The key text is not kept.
pub fn load_digest(path: &std::path::Path, uid: u32) -> Result<[u8; 32], String> {
    let mut text = read_key(path, uid)?.into_bytes();
    let key = Scrub(&mut text);
    Ok(Sha256::digest(key.0.as_slice()).into())
}

#[expect(deprecated, reason = "ring 0.17 exposes its fixed-length comparison only through this deprecated API")]
fn same(a: &[u8; 32], b: &[u8; 32]) -> bool {
    ring::constant_time::verify_slices_are_equal(a, b).is_ok()
}

fn auth_error(message: &str, status: u16) -> ApiError {
    let mut e = ApiError::status(message, status);
    if status == 401 {
        e.kind = Some("authentication_error".into());
        e.headers = vec![("WWW-Authenticate".into(), "Bearer".into())];
    }
    e
}

/// authorize: Ok when the request carries the key; AuthError (401, or 400 for a repeated header) when not. Every
/// compare runs, so the time depends on neither the length nor the first wrong byte.
pub fn authorize(headers: &Headers, digest: &[u8; 32]) -> Result<(), ApiError> {
    let bearers = headers.get_all("Authorization");
    let api_keys = headers.get_all("x-api-key");
    if bearers.len() > 1 || api_keys.len() > 1 {
        return Err(auth_error(DUPLICATE_TEXT, 400));
    }
    let mut passed = !(bearers.is_empty() && api_keys.is_empty());
    for header in bearers {
        let (scheme, given) = header.split_once(' ').unwrap_or((header, ""));
        let ok = same(&digest_of(crate::api::py_strip(given)), digest);
        passed &= ok & (scheme.to_lowercase() == "bearer");
    }
    for header in api_keys {
        passed &= same(&digest_of(crate::api::py_strip(header)), digest);
    }
    if passed {
        Ok(())
    } else {
        Err(auth_error(AUTH_TEXT, 401))
    }
}

/// KeyGate: what the native HTTP service holds, the digest only.
pub struct NativeKeyGate(pub [u8; 32]);

impl crate::service::KeyGate for NativeKeyGate {
    fn check(&self, headers: &Headers) -> Result<(), ApiError> {
        authorize(headers, &self.0)
    }
}

/// is_loopback: 127.0.0.0/8 and ::1 only. An IPv4-mapped address is not loopback here.
pub fn is_loopback(ip: Ip) -> bool {
    match ip {
        Ip::V4(_) => ip.in_network("127.0.0.0/8"),
        Ip::V6(v) => v == 1,
    }
}

/// container_open_bind: the image switch is exactly "1", a marker file exists, and the address is 0.0.0.0 or ::.
pub fn container_open_bind(host: Ip, switch: Option<&str>, markers: &[String]) -> bool {
    switch == Some("1") && host.is_unspecified() && markers.iter().any(|m| std::path::Path::new(m).exists())
}

/// is_private_bind: loopback, RFC1918, link-local or ULA only.
pub fn is_private_bind(ip: Ip) -> bool {
    is_loopback(ip) || PRIVATE_NETWORKS.iter().any(|net| ip.in_network(net))
}

/// bind_error: the refusal when this bind address needs a key and none is set.
pub fn bind_error(host: Ip, has_key: bool, open_bind: bool) -> Option<String> {
    if has_key || is_private_bind(host) || open_bind {
        return None;
    }
    Some(format!(
        "Address {host} is not a private address. Set a key with --api-key-file (./crucible api-key makes the file), or listen on a private address such as 192.168.1.2 or 127.0.0.1."
    ))
}

/// The address text for the bind rule tests.
pub fn parse(text: &str) -> Ip {
    ip_address(text).expect("an address literal")
}

#[cfg(test)]
mod tests {
    //! Mirrors the helper tests of server/tests/test_api_key.py (KeyFileTest, the authorize tests, BindRuleTest).
    use super::*;
    use proptest::prelude::*;
    use std::os::unix::fs::PermissionsExt;

    fn key_value() -> String {
        format!("crucible-{}abcdefghij{}ABCDEFG", "0123456789", "klmnopqrstuvwxyz")
    }

    fn uid() -> u32 {
        // SAFETY: geteuid has no preconditions.
        unsafe { libc::geteuid() }
    }

    fn folder(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("crs-key-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn key_file(dir: &std::path::Path, text: &str, mode: u32) -> std::path::PathBuf {
        let p = dir.join("key");
        std::fs::write(&p, text).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(mode)).unwrap();
        p
    }

    proptest! {
        #[test]
        fn prop_key_grammar_and_length(len in 0usize..300, ch in any::<char>()) {
            let mut text = "z".repeat(len);
            prop_assert_eq!(key_ok(&text), (32..=256).contains(&len));
            text.insert(len / 2, ch);
            let allowed = ch.is_ascii_alphanumeric() || "._~+/=-".contains(ch);
            prop_assert_eq!(key_ok(&text), allowed && (31..=255).contains(&len));
        }

        #[test]
        fn prop_header_formats_agree(token in "[a-zA-Z0-9._~+/=-]{32,64}", spaces in 1usize..5) {
            let digest = digest_of(&token);
            let bearer = format!("BeArEr{}{token}", " ".repeat(spaces));
            let direct = format!("\t{token} ");
            for h in [headers(&[("Authorization", &bearer)]), headers(&[("X-Api-Key", &direct)])] {
                prop_assert!(authorize(&h, &digest).is_ok());
            }
        }

        #[test]
        fn prop_private_v4_matches_explicit_ranges(
            a in prop_oneof![Just(10u8), Just(127), Just(169), Just(172), Just(192), any::<u8>()],
            b in any::<u8>(), tail in any::<u16>()
        ) {
            let raw = u32::from_be_bytes([a, b, (tail >> 8) as u8, tail as u8]);
            let expected = matches!((a, b), (10 | 127, _) | (169, 254) | (172, 16..=31) | (192, 168));
            prop_assert_eq!(is_private_bind(Ip::V4(raw)), expected);
            prop_assert!(!is_private_bind(Ip::V6((0xffffu128 << 32) | u128::from(raw))));
        }
    }

    proptest! {
        #[test]
        fn io_hardening_key_reads_the_suffix_after_a_valid_prefix(split in 32usize..64) {
            use std::io::Read;
            let key = "z".repeat(64);
            let (head, tail) = key.as_bytes().split_at(split);
            prop_assert_eq!(read_key_text(head.chain(tail), "test").unwrap(), key);
        }
    }

    #[test]
    fn io_hardening_key_retries_interrupts_and_checks_late_errors() {
        use std::io::Read;
        struct Once(Option<i32>);
        impl Read for Once {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                self.0.take().map_or(Ok(0), |errno| Err(std::io::Error::from_raw_os_error(errno)))
            }
        }
        let head = [b'a'; 32];
        let tail = [b'b'; 32];
        let reader = head.as_slice().chain(Once(Some(libc::EINTR))).chain(tail.as_slice());
        assert_eq!(read_key_text(reader, "test").unwrap(), "a".repeat(32) + &"b".repeat(32));
        let reader = head.as_slice().chain(Once(Some(libc::EACCES)));
        assert_eq!(read_key_text(reader, "test").unwrap_err(), "Cannot read the API key file test: Permission denied.");
        let mut oversized = head.as_slice().chain(std::io::repeat(b' '));
        assert!(read_key_text(&mut oversized, "test").unwrap_err().contains("larger than 1024 bytes"));
    }

    #[test]
    fn io_hardening_key_guard_scrubs_bytes_on_drop() {
        let mut bytes = key_value().into_bytes();
        let len = bytes.len();
        drop(Scrub(&mut bytes));
        assert_eq!(bytes, vec![0; len]);
    }

    #[test]
    fn io_hardening_digest_compares_every_position_and_errno_keeps_its_text() {
        assert_eq!(strerror(libc::ENOENT), "No such file or directory");
        assert_eq!(strerror(libc::EACCES), "Permission denied");
        let expected = digest_of(&key_value());
        assert!(same(&expected, &expected));
        for idx in 0..expected.len() {
            let mut different = expected;
            different[idx] ^= 1;
            assert!(!same(&expected, &different));
        }
    }

    #[test]
    fn a_good_file_gives_the_digest_and_not_the_text() {
        let key = key_value();
        let d = folder("good");
        let p = key_file(&d, &format!("{key}\n"), 0o600);
        assert_eq!(load_digest(&p, uid()).unwrap(), digest_of(&key));
        let p = key_file(&d, &key, 0o400);
        assert_eq!(read_key(&p, uid()).unwrap(), key);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn refusals_name_the_path_and_never_the_content() {
        let key = key_value();
        let d = folder("bad");
        let missing = d.join("missing");
        let e = read_key(&missing, uid()).unwrap_err();
        assert_eq!(e, format!("Cannot open the API key file {}: No such file or directory.", missing.display()));
        let p = key_file(&d, &format!("{key}\n"), 0o644);
        let e = read_key(&p, uid()).unwrap_err();
        assert!(e.contains("can be read by other users. Run: chmod 600"), "{e}");
        assert!(!e.contains(&key));
        let link = d.join("link");
        std::os::unix::fs::symlink(&p, &link).unwrap();
        assert!(read_key(&link, uid()).unwrap_err().contains("is a symbolic link"));
        assert!(read_key(&d, uid()).unwrap_err().contains("is not a regular file"));
        let p = key_file(&d, &format!("{key}\n"), 0o600);
        assert!(read_key(&p, uid() + 1).unwrap_err().contains("is not the user that runs the server"));
        let p = key_file(&d, &"a".repeat(1025), 0o600);
        assert!(read_key(&p, uid()).unwrap_err().contains("is larger than 1024 bytes"));
        for bad in [
            "short",
            &"a".repeat(257),
            "with space in the middle of the key text 0123",
            "kéy-0123456789012345678901234567890",
        ] {
            let p = key_file(&d, bad, 0o600);
            assert!(read_key(&p, uid()).unwrap_err().contains("does not hold a valid key"), "{bad}");
        }
        for good in ["a".repeat(32), "a".repeat(256)] {
            let p = key_file(&d, &good, 0o600);
            assert!(read_key(&p, uid()).is_ok());
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    fn headers(pairs: &[(&str, &str)]) -> Headers {
        Headers::new(pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect())
    }

    #[test]
    fn bearer_and_x_api_key_and_their_refusals() {
        let key = key_value();
        let d = digest_of(&key);
        assert!(authorize(&headers(&[("Authorization", &format!("Bearer {key}"))]), &d).is_ok());
        assert!(authorize(&headers(&[("authorization", &format!("bEaReR {key}"))]), &d).is_ok());
        assert!(authorize(&headers(&[("x-api-key", &key)]), &d).is_ok());
        let e = authorize(&headers(&[]), &d).unwrap_err();
        assert_eq!((e.status, e.message.as_str(), e.kind.as_deref()), (401, AUTH_TEXT, Some("authentication_error")));
        assert_eq!(e.headers, [("WWW-Authenticate".to_string(), "Bearer".to_string())]);
        let both = headers(&[("Authorization", &format!("Bearer {key}")), ("x-api-key", "wrong")]);
        assert_eq!(authorize(&both, &d).unwrap_err().status, 401);
        let twice = headers(&[("x-api-key", &key), ("X-Api-Key", &key)]);
        let e = authorize(&twice, &d).unwrap_err();
        assert_eq!((e.status, e.message.as_str(), e.headers.len()), (400, DUPLICATE_TEXT, 0));
        assert!(authorize(&headers(&[("Authorization", &format!("Basic {key}"))]), &d).is_err());
    }

    #[test]
    fn the_bind_rule() {
        for host in ["127.0.0.1", "127.0.0.2", "127.255.255.254", "::1"] {
            assert!(is_loopback(parse(host)));
            assert_eq!(bind_error(parse(host), false, false), None);
        }
        for host in [
            "0.0.0.0",
            "::",
            "192.0.2.7",
            "198.51.100.9",
            "2001:db8::7",
            "::ffff:127.0.0.1",
            "::ffff:0.0.0.0",
            "::ffff:192.0.2.7",
            "0:0:0:0:0:ffff:7f00:1",
            "::2",
            "128.0.0.1",
            "126.255.255.255",
            "224.0.0.1",
            "255.255.255.255",
            "1.1.1.1",
        ] {
            assert!(!is_loopback(parse(host)), "{host}");
            let text = bind_error(parse(host), false, false).unwrap();
            assert!(text.contains("--api-key-file") && text.contains("private address"), "{host}");
            assert_eq!(bind_error(parse(host), true, false), None);
        }
        for host in ["10.1.2.3", "172.16.0.1", "192.168.1.2", "169.254.1.1", "fd00::1", "fe80::1"] {
            assert_eq!(bind_error(parse(host), false, false), None, "{host}");
        }
        let d = folder("marker");
        let marker = d.join(".dockerenv");
        std::fs::write(&marker, "").unwrap();
        let markers = vec![d.join("none").to_string_lossy().to_string(), marker.to_string_lossy().to_string()];
        assert!(container_open_bind(parse("0.0.0.0"), Some("1"), &markers));
        assert!(container_open_bind(parse("::"), Some("1"), &markers));
        assert!(!container_open_bind(parse("::"), Some("true"), &markers));
        assert!(!container_open_bind(parse("::ffff:0.0.0.0"), Some("1"), &markers));
        assert!(!container_open_bind(parse("0.0.0.0"), Some("1"), &markers[..1]));
        std::fs::remove_dir_all(d).unwrap();
    }
}
