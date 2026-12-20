//! The part of Python's ipaddress module that server/__main__.py and server/api_key.py use: ip_address(text) with the
//! exact IPv4 and IPv6 text rules of Python 3.14, str() of an address, and the network tests of api_key.py.

/// ipaddress.IPv4Address or IPv6Address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ip {
    V4(u32),
    V6(u128),
}

/// IPv4Address._ip_int_from_string: four decimal octets, no leading zero, each at most 255.
pub fn parse_v4(text: &str) -> Option<u32> {
    let parts: Vec<&str> = text.split('.').collect();
    if parts.len() != 4 {
        return None;
    }
    let mut value: u32 = 0;
    for p in parts {
        if p.is_empty() || p.len() > 3 || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if p.len() > 1 && p.starts_with('0') {
            return None;
        }
        let octet: u32 = p.parse().ok()?;
        if octet > 255 {
            return None;
        }
        value = (value << 8) | octet;
    }
    Some(value)
}

/// IPv6Address._ip_int_from_string (no scope id: the caller refuses "%").
pub fn parse_v6(text: &str) -> Option<u128> {
    if text.is_empty() {
        return None;
    }
    let mut parts: Vec<String> = text.split(':').map(str::to_string).collect();
    if parts.len() < 3 {
        return None;
    }
    if parts.last().is_some_and(|p| p.contains('.')) {
        let v4 = parse_v4(&parts.pop()?)?;
        parts.push(format!("{:x}", (v4 >> 16) & 0xffff));
        parts.push(format!("{:x}", v4 & 0xffff));
    }
    if parts.len() > 9 {
        return None;
    }
    let mut skip: Option<usize> = None;
    for (i, p) in parts.iter().enumerate().take(parts.len() - 1).skip(1) {
        if p.is_empty() {
            if skip.is_some() {
                return None;
            }
            skip = Some(i);
        }
    }
    let (hi, lo, skipped);
    if let Some(s) = skip {
        let mut parts_hi = s;
        let mut parts_lo = parts.len() - s - 1;
        if parts[0].is_empty() {
            parts_hi -= 1;
            if parts_hi != 0 {
                return None;
            }
        }
        if parts.last().is_some_and(|p| p.is_empty()) {
            parts_lo -= 1;
            if parts_lo != 0 {
                return None;
            }
        }
        let count = 8i64 - (parts_hi + parts_lo) as i64;
        if count < 1 {
            return None;
        }
        hi = parts_hi;
        lo = parts_lo;
        skipped = count as usize;
    } else {
        if parts.len() != 8 || parts[0].is_empty() || parts[7].is_empty() {
            return None;
        }
        hi = parts.len();
        lo = 0;
        skipped = 0;
    }
    let hextet = |p: &str| -> Option<u128> {
        if p.is_empty() || p.len() > 4 || !p.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u128::from_str_radix(p, 16).ok()
    };
    let mut value: u128 = 0;
    for p in &parts[..hi] {
        value = (value << 16) | hextet(p)?;
    }
    value = value.checked_shl(16 * skipped as u32).unwrap_or(0);
    for p in &parts[parts.len() - lo..] {
        value = (value << 16) | hextet(p)?;
    }
    Some(value)
}

/// ipaddress.ip_address(text): IPv4 first, then IPv6.
pub fn ip_address(text: &str) -> Option<Ip> {
    if let Some(v) = parse_v4(text) {
        return Some(Ip::V4(v));
    }
    if text.contains('%') {
        return None;
    }
    parse_v6(text).map(Ip::V6)
}

fn v4_text(v: u32) -> String {
    format!("{}.{}.{}.{}", v >> 24, (v >> 16) & 255, (v >> 8) & 255, v & 255)
}

impl Ip {
    pub fn version(&self) -> u8 {
        match self {
            Ip::V4(_) => 4,
            Ip::V6(_) => 6,
        }
    }

    /// is_unspecified
    pub fn is_unspecified(&self) -> bool {
        matches!(self, Ip::V4(0) | Ip::V6(0))
    }

    /// ipv4_mapped of an IPv6 address
    fn mapped(v: u128) -> Option<u32> {
        ((v >> 32) == 0xffff).then_some(v as u32)
    }

    /// ip in ip_network(net) for a network of the same version.
    pub fn in_network(&self, net: &str) -> bool {
        let Some((base, bits)) = net.split_once('/') else { return false };
        let Ok(bits) = bits.parse::<u32>() else { return false };
        match (self, ip_address(base)) {
            (Ip::V4(v), Some(Ip::V4(b))) => (v ^ b).leading_zeros() >= bits,
            (Ip::V6(v), Some(Ip::V6(b))) => (v ^ b).leading_zeros() >= bits,
            _ => false,
        }
    }
}

impl std::fmt::Display for Ip {
    /// str(address): dotted IPv4; IPv6 with the longest zero run (of two or more) as "::", IPv4-mapped as ::ffff:a.b.c.d.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Ip::V4(v) => f.write_str(&v4_text(v)),
            Ip::V6(v) => {
                if let Some(m) = Ip::mapped(v) {
                    return write!(f, "::ffff:{}", v4_text(m));
                }
                let mut hextets: Vec<String> =
                    (0..8).map(|i| format!("{:x}", (v >> (112 - 16 * i)) & 0xffff)).collect();
                let (mut best_start, mut best_len, mut start, mut len) = (0usize, 0usize, None::<usize>, 0usize);
                for (i, h) in hextets.iter().enumerate() {
                    if h == "0" {
                        len += 1;
                        let s = *start.get_or_insert(i);
                        if len > best_len {
                            best_len = len;
                            best_start = s;
                        }
                    } else {
                        len = 0;
                        start = None;
                    }
                }
                if best_len > 1 {
                    let end = best_start + best_len;
                    if end == hextets.len() {
                        hextets.push(String::new());
                    }
                    hextets.splice(best_start..end, [String::new()]);
                    if best_start == 0 {
                        hextets.insert(0, String::new());
                    }
                }
                f.write_str(&hextets.join(":"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn s(t: &str) -> String {
        ip_address(t).map(|i| i.to_string()).unwrap_or_else(|| "ERR".into())
    }

    #[test]
    fn regression_invalid_network_prefixes_do_not_match() {
        for net in ["127.0.0.0/33", "127.0.0.0", "127.0.0.0/", "127.0.0.0/-1"] {
            assert!(!Ip::V4(0x7f00_0001).in_network(net));
        }
        assert!(!Ip::V6(1).in_network("::/129"));
    }

    proptest! {
        #[test]
        fn prop_ipv4_matches_standard_library(raw in any::<u32>()) {
            let address = std::net::Ipv4Addr::from(raw);
            prop_assert_eq!(ip_address(&address.to_string()), Some(Ip::V4(raw)));
            prop_assert_eq!(Ip::V4(raw).to_string(), address.to_string());
            let mapped = address.to_ipv6_mapped();
            prop_assert_eq!(parse_v6(&mapped.to_string()), Some(u128::from(mapped)));
        }

        #[test]
        fn prop_ipv6_compression_matches_standard_library(mut groups in any::<[u16; 8]>(), mask in any::<u8>()) {
            for (i, group) in groups.iter_mut().enumerate() {
                if mask & (1 << i) != 0 {
                    *group = 0;
                }
            }
            let addr = std::net::Ipv6Addr::from(groups);
            let ip = Ip::V6(u128::from(addr));
            prop_assert_eq!(ip.to_string(), addr.to_string());
            prop_assert_eq!(ip_address(&addr.to_string().to_uppercase()), Some(ip));
        }

        #[test]
        fn prop_network_membership_matches_prefix_mask(raw in any::<u128>(), bits in 0..=128u32, flip in 0..128u32) {
            let mask = u128::MAX.checked_shl(128 - bits).unwrap_or(0);
            let base = raw & mask;
            let net = format!("{}/{bits}", std::net::Ipv6Addr::from(base));
            let candidate = raw ^ (1 << flip);
            prop_assert_eq!(Ip::V6(candidate).in_network(&net), candidate & mask == base);
        }
    }

    #[test]
    fn str_matches_python() {
        // python3.14 -c "import ipaddress as i; print(i.ip_address(t))"
        for (t, want) in [
            ("::ffff:192.0.2.7", "::ffff:192.0.2.7"),
            ("0:0:0:0:0:ffff:7f00:1", "::ffff:127.0.0.1"),
            ("::1.2.3.4", "::102:304"),
            ("1:0:0:1:0:0:0:1", "1:0:0:1::1"),
            ("::", "::"),
            ("FE80::1", "fe80::1"),
            ("::ffff:0.0.0.0", "::ffff:0.0.0.0"),
            ("2001:db8:0:0:1:0:0:1", "2001:db8::1:0:0:1"),
            ("1::", "1::"),
            ("0::0:0", "::"),
            ("1:2:3:4:5:6:7::", "1:2:3:4:5:6:7:0"),
            ("127.0.0.1", "127.0.0.1"),
        ] {
            assert_eq!(s(t), want, "{t}");
        }
    }

    #[test]
    fn refusals_match_python() {
        for t in [
            "01.2.3.4",
            "1.2.3",
            "256.1.1.1",
            "1.2.3.4 ",
            " 1.2.3.4",
            "1.2.3.04",
            "::ffff:01.2.3.4",
            "1:2:3:4:5:6:7:8:9",
            "1::2::3",
            ":1::2",
            "::1.2.3",
            "\u{ff11}.2.3.4",
            "",
            "fe80::1%eth0",
            "localhost",
        ] {
            assert_eq!(s(t), "ERR", "{t:?}");
        }
    }

    #[test]
    fn networks() {
        assert!(ip_address("127.9.9.9").unwrap().in_network("127.0.0.0/8"));
        assert!(!ip_address("128.0.0.1").unwrap().in_network("127.0.0.0/8"));
        assert!(ip_address("fd00::1").unwrap().in_network("fc00::/7"));
        assert!(!ip_address("::ffff:10.0.0.1").unwrap().in_network("10.0.0.0/8"));
    }
}
