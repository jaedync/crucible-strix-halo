//! server/hosts.py: the Host header rule.
pub const ALLOWED_HOSTS_ENV: &str = "CRUCIBLE_ALLOWED_HOSTS";
pub const MAX_PORT: u32 = 65535;
pub const REFUSED: &str = "The Host header is not allowed. For the service or a server that ./crucible start made, run \
`./crucible setup --allowed-host NAME` (it restarts the server). For a server that you start by hand with python -m server, \
add the name to CRUCIBLE_ALLOWED_HOSTS (comma-separated) or give it to --allowed-host.";

pub type Allowed = Vec<(String, Option<String>)>;

fn py_repr_str(s: &str) -> String {
    crucible_chat::qwen4::py_repr(&crucible_chat::Value::str(s))
}

/// split_host: (lowercase host, port text) or an error text.
pub fn split_host(text: &str) -> Result<(String, Option<String>), String> {
    let text = crate::api::py_strip(text).to_lowercase();
    let (mut host, port): (String, Option<String>);
    if text.starts_with('[') {
        let end = text.find(']').ok_or_else(|| format!("{} is not a host name", py_repr_str(&text)))?;
        let (h, rest) = text.split_at(end + 1);
        if h.len() < 3 || (!rest.is_empty() && !rest.starts_with(':')) {
            return Err(format!("{} is not a host name", py_repr_str(&text)));
        }
        host = h.to_string();
        port = rest.strip_prefix(':').map(str::to_string);
        if port.as_deref() == Some("") {
            return Err(format!("{} has an empty port", py_repr_str(&text)));
        }
    } else {
        match text.split_once(':') {
            Some((h, p)) => {
                host = h.to_string();
                port = Some(p.to_string());
            }
            None => {
                host = text.clone();
                port = None;
            }
        }
        if port.as_deref().unwrap_or("").contains(':') {
            return Err(format!("{} is not a host name", py_repr_str(&text)));
        }
    }
    if host.ends_with('.') && !host.starts_with('[') {
        host.pop();
    }
    if host.is_empty() || host.chars().any(|c| crate::api::py_isspace(c) || "/@,*\\?#".contains(c)) {
        return Err(format!("{} is not a host name", py_repr_str(&text)));
    }
    if let Some(p) = &port {
        let ok = p.is_ascii()
            && crate::api::py_isdecimal(p)
            && p.trim_start_matches('0').len() <= 5
            && p.parse::<u32>().map(|n| n > 0 && n <= MAX_PORT).unwrap_or(false);
        if !ok {
            return Err(format!("{} has a port outside 1 to {MAX_PORT}", py_repr_str(&text)));
        }
    }
    let port = port.map(|p| p.parse::<u32>().unwrap().to_string());
    Ok((host, port))
}

pub fn parse_allowed_hosts(text: Option<&str>) -> Result<Option<Allowed>, String> {
    let Some(text) = text else { return Ok(None) };
    let mut entries = vec![];
    for entry in text.split(',') {
        if crate::api::py_strip(entry).is_empty() {
            continue;
        }
        entries.push(split_host(entry)?);
    }
    Ok(if entries.is_empty() { None } else { Some(entries) })
}

pub fn resolve_allowed_hosts(flags: &[String], env: Option<&str>) -> Result<Option<Allowed>, String> {
    if !flags.is_empty() {
        let allowed = parse_allowed_hosts(Some(&flags.join(","))).map_err(|e| format!("--allowed-host: {e}"))?;
        return match allowed {
            None => Err("--allowed-host names no host".into()),
            some => Ok(some),
        };
    }
    parse_allowed_hosts(env).map_err(|e| format!("{ALLOWED_HOSTS_ENV}: {e}"))
}

pub fn host_allowed(header: Option<&str>, allowed: Option<&[(String, Option<String>)]>) -> bool {
    let Some(allowed) = allowed else { return true };
    let Some(header) = header else { return false };
    let Ok((host, port)) = split_host(header) else { return false };
    allowed.iter().any(|(name, limit)| *name == host && (limit.is_none() || *limit == port))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn dns_case_and_root_dot_preserve_the_port_rule(name in "[a-z]{1,15}", port in 1u16..=65535) {
            let host = format!("{name}.example");
            let qualified = format!("{}.:00{port}", host.to_ascii_uppercase());
            let exact = parse_allowed_hosts(Some(&qualified)).unwrap();
            let any_port = parse_allowed_hosts(Some(&host)).unwrap();
            let canonical = format!("{host}:{port}");
            prop_assert!(host_allowed(Some(&canonical), exact.as_deref()));
            prop_assert!(!host_allowed(Some(&host), exact.as_deref()));
            prop_assert!(host_allowed(Some(&qualified), any_port.as_deref()));
        }

        #[test]
        fn ip_literals_round_trip_with_explicit_ports(ip in any::<u128>(), port in 1u16..=65535) {
            let ipv6 = format!("[{}]", std::net::Ipv6Addr::from(ip));
            let ipv4 = std::net::Ipv4Addr::from(ip as u32).to_string();
            for host in [ipv4, ipv6] {
                let text = format!("{}:{port}", host.to_ascii_uppercase());
                prop_assert_eq!(split_host(&text).unwrap(), (host, Some(port.to_string())));
            }
        }
    }

    #[test]
    fn unfinished_unicode_host_is_a_configuration_error() {
        assert!(resolve_allowed_hosts(&["[café".into()], None).is_err());
    }
}
