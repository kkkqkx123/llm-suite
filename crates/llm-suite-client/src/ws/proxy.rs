//! Socket routing for the WebSocket transport.
//!
//! `tokio-tungstenite` has no proxy support, so the tunnel has to be opened
//! by hand before the handshake starts. Two rules are inherited from
//! `llm-suite-proxy` and must stay true here:
//!
//! - error messages never contain the configured URL (proxy URLs commonly
//!   carry credentials in their userinfo), and
//! - a bypass list is consulted before the proxy is used.
//!
//! Supported routes: direct, `http://` proxies (plain `CONNECT`), and
//! `socks5://` / `socks5h://`. `https://` proxies (TLS *to the proxy*) and
//! `socks4*` are rejected with a clear error instead of being silently
//! downgraded to a different protocol; a profile that needs them keeps using
//! the HTTP transport, or `fallback_to_http` degrades automatically.

use std::io;
use std::net::IpAddr;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use llm_suite_codec::error::LlmError;

/// Schemes this transport can actually route.
const SUPPORTED_SCHEMES: [&str; 3] = ["http", "socks5", "socks5h"];

/// A parsed proxy route. Credentials stay in memory only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxyRoute {
    scheme: String,
    host: String,
    port: u16,
    credentials: Option<(String, String)>,
}

impl ProxyRoute {
    /// Parse `scheme://[user[:pass]@]host[:port]`.
    ///
    /// Errors never quote the URL: only the scheme is safe to render.
    pub fn parse(url: &str) -> Result<Self, LlmError> {
        let trimmed = url.trim();
        let (scheme, rest) = trimmed
            .split_once("://")
            .ok_or_else(|| LlmError::ProxyError("proxy URL could not be parsed".to_string()))?;
        let scheme = scheme.to_ascii_lowercase();
        if !SUPPORTED_SCHEMES.contains(&scheme.as_str()) {
            return Err(LlmError::ProxyError(format!(
                "proxy scheme '{scheme}' is not supported for WebSocket sockets; \
                 supported: http, socks5, socks5h"
            )));
        }

        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        if authority.is_empty() {
            return Err(LlmError::ProxyError(
                "proxy URL has no host".to_string(),
            ));
        }
        let (credentials, host_port) = match authority.rsplit_once('@') {
            Some((userinfo, host_port)) => {
                let (user, pass) = match userinfo.split_once(':') {
                    Some((u, p)) => (u.to_string(), p.to_string()),
                    None => (userinfo.to_string(), String::new()),
                };
                (Some((user, pass)), host_port)
            }
            None => (None, authority),
        };

        let (host, port) = split_host_port(host_port)?;
        if host.is_empty() {
            return Err(LlmError::ProxyError(
                "proxy URL has no host".to_string(),
            ));
        }
        let default_port = if scheme == "https" { 443 } else { 8080 };

        Ok(Self {
            scheme,
            host,
            port: port.unwrap_or(default_port),
            credentials,
        })
    }

    /// `host:port` of the proxy endpoint, bracket-wrapped for IPv6 literals.
    fn authority(&self) -> String {
        format_authority(&self.host, self.port)
    }
}

/// Split `host`, `host:port`, `[v6]` or `[v6]:port` without a URL parser.
fn split_host_port(value: &str) -> Result<(String, Option<u16>), LlmError> {
    if let Some(rest) = value.strip_prefix('[') {
        let (host, after) = rest.split_once(']').ok_or_else(|| {
            LlmError::ProxyError("proxy URL has a malformed IPv6 host".to_string())
        })?;
        let port = match after.strip_prefix(':') {
            Some(port) => Some(port.parse::<u16>().map_err(|_| {
                LlmError::ProxyError("proxy URL has an invalid port".to_string())
            })?),
            None if after.is_empty() => None,
            None => {
                return Err(LlmError::ProxyError(
                    "proxy URL has an invalid authority".to_string(),
                ))
            }
        };
        return Ok((host.to_string(), port));
    }

    match value.rsplit_once(':') {
        Some((host, port)) if port.chars().all(|c| c.is_ascii_digit()) && !port.is_empty() => Ok((
            host.to_string(),
            Some(
                port.parse::<u16>()
                    .map_err(|_| LlmError::ProxyError("proxy URL has an invalid port".to_string()))?,
            ),
        )),
        _ => Ok((value.to_string(), None)),
    }
}

fn format_authority(host: &str, port: u16) -> String {
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// True when `host` is in the profile's bypass list.
///
/// Semantics follow the `NO_PROXY` spelling the HTTP path relies on: `*`,
/// domain names with or without a leading dot, bare IPs, `ip/prefix` CIDR
/// blocks, and an optional `:port` suffix that must then match too.
pub fn is_bypassed(no_proxy: &[String], host: &str, port: u16) -> bool {
    let host = host.trim_matches(['[', ']']).to_ascii_lowercase();
    if host.is_empty() {
        return false;
    }
    let host_ip: Option<IpAddr> = host.parse().ok();

    for raw in no_proxy {
        let entry = raw.trim();
        if entry.is_empty() {
            continue;
        }
        if entry == "*" {
            return true;
        }

        if let Some((network, prefix)) = entry.split_once('/') {
            let (Ok(network_ip), Ok(prefix)) = (network.parse::<IpAddr>(), prefix.parse::<u8>())
            else {
                continue;
            };
            if let Some(ip) = host_ip {
                if in_network(ip, network_ip, prefix) {
                    return true;
                }
            }
            continue;
        }

        // An entry may pin a port; when it does, only that port bypasses.
        let (entry_host, entry_port) = match entry.rsplit_once(':') {
            Some((h, p)) if p.chars().all(|c| c.is_ascii_digit()) && !p.is_empty() => {
                (h, p.parse::<u16>().ok())
            }
            _ => (entry, None),
        };
        if let Some(entry_port) = entry_port {
            if entry_port != port {
                continue;
            }
        }

        let entry_host = entry_host.trim_matches(['[', ']']).to_ascii_lowercase();
        if entry_host.is_empty() {
            continue;
        }
        if entry_host == host {
            return true;
        }
        let suffix = entry_host.strip_prefix('.').unwrap_or(&entry_host);
        if host == suffix || host.ends_with(&format!(".{suffix}")) {
            return true;
        }
    }

    false
}

fn in_network(ip: IpAddr, network: IpAddr, prefix: u8) -> bool {
    match (ip, network) {
        (IpAddr::V4(ip), IpAddr::V4(net)) => {
            if prefix > 32 {
                return false;
            }
            let mask = if prefix == 0 { 0 } else { u32::MAX << (32 - prefix) };
            (u32::from(ip) & mask) == (u32::from(net) & mask)
        }
        (IpAddr::V6(ip), IpAddr::V6(net)) => {
            if prefix > 128 {
                return false;
            }
            let mask = if prefix == 0 {
                0
            } else {
                u128::MAX << (128 - prefix)
            };
            (u128::from(ip) & mask) == (u128::from(net) & mask)
        }
        _ => false,
    }
}

/// Open a TCP stream to `host:port`, tunnelling through `proxy` unless the
/// host is bypassed.
///
/// The returned stream is always a plain `TcpStream`; TLS for a `wss://`
/// endpoint is layered on top by the handshake, which keeps every route
/// (direct, CONNECT, SOCKS) on one code path.
pub async fn connect_tcp(
    host: &str,
    port: u16,
    proxy: Option<&str>,
    no_proxy: &[String],
    connect_timeout: Option<std::time::Duration>,
) -> Result<TcpStream, LlmError> {
    let route = match proxy {
        Some(url) if !is_bypassed(no_proxy, host, port) => Some(ProxyRoute::parse(url)?),
        _ => None,
    };

    let connect = async {
        match route {
            None => TcpStream::connect(format_authority(host, port)).await,
            Some(route) if route.scheme == "http" => {
                let stream = TcpStream::connect(route.authority()).await?;
                http_connect(stream, &route, host, port).await
            }
            Some(route) => {
                let target = format_authority(host, port);
                let stream = match route.credentials.as_ref() {
                    Some((user, pass)) => {
                        tokio_socks::tcp::Socks5Stream::connect_with_password(
                            route.authority().as_str(),
                            target.as_str(),
                            user.as_str(),
                            pass.as_str(),
                        )
                        .await
                        .map_err(|err| {
                            // Credentials are in the request, never in the
                            // rendered error.
                            io::Error::other(format!("socks5 handshake failed: {err}"))
                        })?
                    }
                    None => tokio_socks::tcp::Socks5Stream::connect(
                        route.authority().as_str(),
                        target.as_str(),
                    )
                    .await
                    .map_err(|err| io::Error::other(format!("socks5 handshake failed: {err}")))?,
                };
                Ok(stream.into_inner())
            }
        }
    };

    let result = match connect_timeout {
        Some(timeout) => tokio::time::timeout(timeout, connect)
            .await
            .map_err(|_| {
                LlmError::WsConnect(format!(
                    "connecting to {host} timed out after {}ms",
                    timeout.as_millis()
                ))
            })?,
        None => connect.await,
    };

    result.map_err(|err| LlmError::WsConnect(format!("connecting to {host} failed: {err}")))
}

/// Perform the `CONNECT` handshake over an established proxy connection.
async fn http_connect(
    mut stream: TcpStream,
    route: &ProxyRoute,
    host: &str,
    port: u16,
) -> io::Result<TcpStream> {
    let target = format_authority(host, port);
    let mut request = format!(
        "CONNECT {target} HTTP/1.1\r\nHost: {target}\r\nProxy-Connection: Keep-Alive\r\n"
    );
    if let Some((user, pass)) = route.credentials.as_ref() {
        let token = base64_encode(format!("{user}:{pass}").as_bytes());
        request.push_str(&format!("Proxy-Authorization: Basic {token}\r\n"));
    }
    request.push_str("\r\n");

    stream.write_all(request.as_bytes()).await?;
    stream.flush().await?;

    // Read headers only. A proxy answers with a status line and headers
    // terminated by a blank line; anything the tunnel carries comes after.
    let mut buffer = Vec::with_capacity(512);
    let mut chunk = [0u8; 256];
    loop {
        let read = stream.read(&mut chunk).await?;
        if read == 0 {
            return Err(io::Error::other(
                "proxy closed the connection during CONNECT",
            ));
        }
        buffer.extend_from_slice(&chunk[..read]);
        if buffer.windows(4).any(|window| window == b"\r\n\r\n") {
            break;
        }
        if buffer.len() > 16 * 1024 {
            return Err(io::Error::other("proxy CONNECT response headers too large"));
        }
    }

    let head = String::from_utf8_lossy(&buffer);
    let status_line = head.lines().next().unwrap_or_default();
    let mut parts = status_line.split_whitespace();
    let _http_version = parts.next();
    let status = parts.next().and_then(|code| code.parse::<u16>().ok());
    if status != Some(200) {
        return Err(io::Error::other(format!(
            "proxy CONNECT rejected with status {}",
            status.map(|code| code.to_string()).unwrap_or_else(|| "unknown".to_string())
        )));
    }

    Ok(stream)
}

/// Minimal standard-alphabet base64 (proxy auth only). Avoids a dependency
/// in the client crate for one 40-byte helper.
fn base64_encode(input: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(triple >> 18) as usize & 0x3f] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 0x3f] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(triple >> 6) as usize & 0x3f] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[triple as usize & 0x3f] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_plain_proxy() {
        let route = ProxyRoute::parse("http://127.0.0.1:7890").unwrap();
        assert_eq!(route.scheme, "http");
        assert_eq!(route.host, "127.0.0.1");
        assert_eq!(route.port, 7890);
        assert!(route.credentials.is_none());
    }

    #[test]
    fn parses_credentials_without_leaking_them_into_errors() {
        let route = ProxyRoute::parse("http://user:secret@proxy.test:3128").unwrap();
        assert_eq!(route.credentials, Some(("user".to_string(), "secret".to_string())));
        assert_eq!(route.authority(), "proxy.test:3128");
    }

    #[test]
    fn rejects_schemes_it_cannot_route_and_names_only_the_scheme() {
        for url in ["https://proxy.test:8443", "socks4://proxy.test:1080"] {
            let error = ProxyRoute::parse(url).unwrap_err().to_string();
            assert!(
                !error.contains("proxy.test"),
                "the host must stay out of the message: {error}"
            );
        }
    }

    #[test]
    fn parses_bracketed_ipv6_proxies() {
        let route = ProxyRoute::parse("socks5://[::1]:1080").unwrap();
        assert_eq!(route.host, "::1");
        assert_eq!(route.port, 1080);
        assert_eq!(route.authority(), "[::1]:1080");
    }

    #[test]
    fn bypass_matches_suffixes_ips_and_wildcards() {
        let any = vec!["*".to_string()];
        assert!(is_bypassed(&any, "api.openai.com", 443));

        let domains = vec!["openai.com".to_string(), ".internal.test".to_string()];
        assert!(is_bypassed(&domains, "api.openai.com", 443));
        assert!(is_bypassed(&domains, "openai.com", 443));
        assert!(is_bypassed(&domains, "svc.internal.test", 443));
        assert!(!is_bypassed(&domains, "example.com", 443));
        // A suffix must sit on a label boundary.
        assert!(!is_bypassed(&domains, "notopenai.com", 443));

        let ips = vec!["10.0.0.0/8".to_string(), "127.0.0.1".to_string()];
        assert!(is_bypassed(&ips, "10.1.2.3", 443));
        assert!(is_bypassed(&ips, "127.0.0.1", 443));
        assert!(!is_bypassed(&ips, "11.0.0.1", 443));
    }

    #[test]
    fn bypass_honors_a_pinned_port() {
        let entries = vec!["api.openai.com:8443".to_string()];
        assert!(is_bypassed(&entries, "api.openai.com", 8443));
        assert!(!is_bypassed(&entries, "api.openai.com", 443));
    }

    #[test]
    fn base64_matches_the_standard_alphabet() {
        assert_eq!(base64_encode(b"user:pass"), "dXNlcjpwYXNz");
        assert_eq!(base64_encode(b"a"), "YQ==");
        assert_eq!(base64_encode(b"ab"), "YWI=");
        assert_eq!(base64_encode(b"abc"), "YWJj");
    }
}
