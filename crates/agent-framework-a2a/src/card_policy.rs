//! Validation of the endpoint URLs an [`AgentCard`](crate::AgentCard) points
//! the client at (upstream .NET #10477, `AgentCardExtensions.IsAllowedAddress`
//! and `AllowedHttpHosts`).
//!
//! An agent card is data served by the remote side, yet its `url` decides
//! where every subsequent JSON-RPC request goes — **including the auth
//! headers configured on the client** ([`crate::A2AClient::with_header`],
//! [`crate::A2AClient::with_bearer_token`]). Adopting it blindly lets whoever
//! controls the card (or anyone able to tamper with an `http` discovery
//! response) redirect those credentials to a host of their choosing, or
//! downgrade them to plaintext. So, mirroring upstream, a card URL is adopted
//! only when it is:
//!
//! 1. **absolute** (parses with a host);
//! 2. **`https`**, unless the caller opted into plain `http` with
//!    [`crate::A2AClient::allow_insecure_http`] (upstream's
//!    `AllowAgentCardHostsInsecureHttp`) — meant for local development and
//!    trusted networks only;
//! 3. **on an allowed host**, when an allowlist was configured with
//!    [`crate::A2AClient::with_allowed_hosts`]. No allowlist (the default)
//!    allows any host; an empty allowlist allows none.
//!
//! Only URLs that come *from a card* are checked. The URL the caller passed
//! to [`crate::A2AClient::from_url`] is the caller's own decision and is used
//! as given, `http` included — exactly as upstream checks only the card's
//! interface addresses, never the address the card was fetched from.

use agent_framework_core::error::{Error, Result};

/// One parsed `allowed_hosts` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
struct AllowedHost {
    /// Normalized host: lowercase, IDNA (punycode), no trailing dot, IPv6
    /// bracketed — the form [`reqwest::Url::host_str`] yields.
    host: String,
    /// `None` = any port (an entry written without one), matching upstream's
    /// `allowAnyPortWhenUnspecified: true`.
    port: Option<u16>,
}

/// The checks applied to card-supplied endpoint URLs. See the module docs.
#[derive(Debug, Clone, Default)]
pub(crate) struct CardUrlPolicy {
    allow_insecure_http: bool,
    /// `None` = any host; `Some(empty)` = no host.
    allowed_hosts: Option<Vec<AllowedHost>>,
}

impl CardUrlPolicy {
    pub(crate) fn set_allow_insecure_http(&mut self, allow: bool) {
        self.allow_insecure_http = allow;
    }

    /// Parse and install an allowlist. Each entry is a host name or IP
    /// literal with an optional port (`contoso.com`, `contoso.com:8443`,
    /// `[::1]:8443`); schemes, paths and wildcards are rejected, as upstream
    /// throws `ArgumentException` for them.
    pub(crate) fn set_allowed_hosts<I, S>(&mut self, hosts: I) -> Result<()>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let parsed = hosts
            .into_iter()
            .map(|h| parse_allowed_host(h.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        self.allowed_hosts = Some(parsed);
        Ok(())
    }

    /// Check a card-supplied endpoint URL, returning a configuration error
    /// naming why it was refused.
    pub(crate) fn check(&self, url: &str) -> Result<()> {
        let refuse = |why: &str| {
            Err(Error::Configuration(format!(
                "A2A agent card URL '{url}' is not allowed: {why}. Card URLs must be absolute and \
                 use https; use A2AClient::allow_insecure_http(true) to accept http, and check \
                 the allowed hosts list if one was configured"
            )))
        };
        let parsed = match reqwest::Url::parse(url) {
            Ok(u) if u.has_host() => u,
            _ => return refuse("not an absolute URL"),
        };
        match parsed.scheme() {
            "https" => {}
            "http" if self.allow_insecure_http => {}
            "http" => return refuse("plain http is not enabled"),
            _ => return refuse("unsupported scheme"),
        }
        if let Some(allowed) = &self.allowed_hosts {
            let host = normalize_host(parsed.host_str().unwrap_or_default());
            let port = parsed.port_or_known_default();
            let ok = allowed
                .iter()
                .any(|a| a.host == host && a.port.is_none_or(|p| Some(p) == port));
            if !ok {
                return refuse("host is not in the allowed hosts list");
            }
        }
        Ok(())
    }
}

fn normalize_host(host: &str) -> String {
    host.trim_end_matches('.').to_ascii_lowercase()
}

fn invalid_entry(entry: &str) -> Error {
    Error::Configuration(format!(
        "invalid A2A allowed host '{entry}': allowed hosts must be DNS names or IP literals with \
         an optional port from 1 to 65535, without schemes, paths, or wildcards; IPv6 literals \
         with a port must be bracketed"
    ))
}

fn parse_allowed_host(entry: &str) -> Result<AllowedHost> {
    let trimmed = entry.trim();
    if trimmed.is_empty()
        || trimmed
            .chars()
            .any(|c| matches!(c, '/' | '?' | '#' | '@' | '*' | '\\') || c.is_whitespace())
    {
        return Err(invalid_entry(entry));
    }

    // Split off an optional port. A bracketed IPv6 literal may carry one; an
    // unbracketed host with several colons is a bare IPv6 literal (no port),
    // matching upstream, where such an entry parses as an IP host.
    let (host, port) = if let Some(rest) = trimmed.strip_prefix('[') {
        let close = rest.find(']').ok_or_else(|| invalid_entry(entry))?;
        let after = &rest[close + 1..];
        let port = match after {
            "" => None,
            p => Some(p.strip_prefix(':').ok_or_else(|| invalid_entry(entry))?),
        };
        (&trimmed[..close + 2], port)
    } else {
        match trimmed.matches(':').count() {
            0 => (trimmed, None),
            1 => {
                let (h, p) = trimmed.split_once(':').expect("one colon");
                (h, Some(p))
            }
            _ => {
                if trimmed.parse::<std::net::Ipv6Addr>().is_err() {
                    return Err(invalid_entry(entry));
                }
                (trimmed, None)
            }
        }
    };
    let port = match port {
        None => None,
        Some(p) => match p.parse::<u16>() {
            // `u16::from_str` accepts a leading `+`; upstream's NumberStyles.None does not.
            Ok(n) if n != 0 && p.bytes().all(|b| b.is_ascii_digit()) => Some(n),
            _ => return Err(invalid_entry(entry)),
        },
    };

    // Let the URL parser validate and normalize the host (IDNA, case, IP
    // literal forms), so entries compare equal to what a card URL yields.
    let for_url = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    let url =
        reqwest::Url::parse(&format!("https://{for_url}/")).map_err(|_| invalid_entry(entry))?;
    let normalized = url
        .host_str()
        .map(normalize_host)
        .filter(|h| !h.is_empty())
        .ok_or_else(|| invalid_entry(entry))?;
    Ok(AllowedHost {
        host: normalized,
        port,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(hosts: &[&str]) -> CardUrlPolicy {
        let mut p = CardUrlPolicy::default();
        p.set_allowed_hosts(hosts).expect("valid hosts");
        p
    }

    #[test]
    fn https_is_allowed_by_default_and_http_needs_the_opt_in() {
        let mut p = CardUrlPolicy::default();
        assert!(p.check("https://agent.example.com/rpc").is_ok());
        assert!(p.check("http://agent.example.com/rpc").is_err());
        p.set_allow_insecure_http(true);
        assert!(p.check("http://agent.example.com/rpc").is_ok());
    }

    #[test]
    fn relative_and_non_http_urls_are_refused() {
        let mut p = CardUrlPolicy::default();
        p.set_allow_insecure_http(true);
        assert!(p.check("/rpc").is_err());
        assert!(p.check("").is_err());
        assert!(p.check("ftp://agent.example.com/rpc").is_err());
        assert!(p.check("file:///etc/passwd").is_err());
    }

    #[test]
    fn no_allowlist_allows_any_host_and_an_empty_one_allows_none() {
        assert!(CardUrlPolicy::default()
            .check("https://anywhere.example/")
            .is_ok());
        assert!(policy(&[]).check("https://anywhere.example/").is_err());
    }

    #[test]
    fn an_entry_without_a_port_allows_any_port() {
        let p = policy(&["Agent.Example.com"]);
        assert!(p.check("https://agent.example.com/rpc").is_ok());
        assert!(p.check("https://agent.example.com:8443/rpc").is_ok());
        assert!(p.check("https://AGENT.example.com./rpc").is_ok());
        assert!(p.check("https://evil.example.com/rpc").is_err());
        assert!(p.check("https://agent.example.com.evil.example/").is_err());
    }

    #[test]
    fn an_entry_with_a_port_allows_only_that_port() {
        let p = policy(&["agent.example.com:8443", "[::1]:9000", "10.0.0.1:443"]);
        assert!(p.check("https://agent.example.com:8443/").is_ok());
        assert!(p.check("https://agent.example.com/").is_err());
        assert!(p.check("https://[::1]:9000/").is_ok());
        assert!(p.check("https://[::1]:9001/").is_err());
        // The default https port counts as 443.
        assert!(p.check("https://10.0.0.1/").is_ok());
    }

    #[test]
    fn ipv6_entries_with_and_without_brackets() {
        let p = policy(&["::1", "[fe80::1]"]);
        assert!(p.check("https://[::1]:1234/").is_ok());
        assert!(p.check("https://[fe80::1]/").is_ok());
    }

    #[test]
    fn malformed_entries_are_rejected() {
        for bad in [
            "",
            "https://agent.example.com",
            "agent.example.com/path",
            "*.example.com",
            "agent.example.com:0",
            "agent.example.com:70000",
            "agent.example.com:+80",
            "agent.example.com:",
            "[::1",
            "[::1]x",
            "user@agent.example.com",
            "not:an:ipv6",
        ] {
            let mut p = CardUrlPolicy::default();
            assert!(p.set_allowed_hosts([bad]).is_err(), "accepted {bad:?}");
        }
    }
}
