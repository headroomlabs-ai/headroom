//! Header filtering and X-Forwarded-* injection.
//!
//! Hop-by-hop headers per RFC 7230 §6.1 must not be forwarded.

use http::header::{HeaderMap, HeaderName, HeaderValue};
use std::net::{IpAddr, Ipv4Addr};

/// Hop-by-hop header names that must be stripped (RFC 7230 §6.1).
/// Note: `Upgrade` is hop-by-hop in general, but for WebSocket the upgrade is
/// handled by the websocket module (axum's WebSocketUpgrade extracts it before
/// we ever try to forward it as plain HTTP).
const HOP_BY_HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
];

/// Some additional headers that are typically managed by the HTTP client and
/// must not be copied across (reqwest/hyper sets them itself).
const CLIENT_MANAGED: &[&str] = &["host", "content-length"];

/// Internal-header prefix dropped from upstream-bound requests when
/// `Config::strip_internal_headers == StripInternalHeaders::Enabled` (PR-A5,
/// fixes P5-49). Case-insensitive prefix match. The Rust path mirrors the
/// Python `_strip_internal_headers` helper.
///
/// Response-side `X-Headroom-*` injection (e.g. `x-headroom-tokens-saved`)
/// is intentionally untouched — that direction is the proxy describing its
/// own work to the client and never crosses an upstream boundary.
pub const INTERNAL_HEADER_PREFIX: &str = "x-headroom-";

/// Returns true if `name` is hop-by-hop and must be stripped.
pub fn is_hop_by_hop(name: &HeaderName) -> bool {
    let n = name.as_str();
    HOP_BY_HOP.iter().any(|h| h.eq_ignore_ascii_case(n))
}

/// Headers we additionally drop before forwarding the request to the upstream
/// (Host is rebuilt by reqwest for the upstream URL; Content-Length recomputed).
pub fn is_request_drop(name: &HeaderName) -> bool {
    if is_hop_by_hop(name) {
        return true;
    }
    let n = name.as_str();
    CLIENT_MANAGED.iter().any(|h| h.eq_ignore_ascii_case(n))
}

/// Returns true when `name` matches the internal `x-headroom-*` prefix
/// (case-insensitive). Pure function, no regex.
pub fn is_internal_header(name: &HeaderName) -> bool {
    name.as_str()
        .to_ascii_lowercase()
        .starts_with(INTERNAL_HEADER_PREFIX)
}

/// Headers we drop on the response side. Same hop-by-hop set; we don't touch
/// content-length since the response body length is known and we want clients
/// to see it.
pub fn is_response_drop(name: &HeaderName) -> bool {
    is_hop_by_hop(name)
}

/// Headers listed inside Connection: must be stripped too. Returns the lower-cased names.
pub fn connection_listed_headers(headers: &HeaderMap) -> Vec<String> {
    headers
        .get_all(http::header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Append `addr` to an existing X-Forwarded-For header, or set it.
pub fn append_xff(headers: &mut HeaderMap, addr: IpAddr) {
    let xff = HeaderName::from_static("x-forwarded-for");
    let new_value = match headers.get(&xff) {
        Some(existing) => match existing.to_str() {
            Ok(s) => format!("{s}, {addr}"),
            Err(_) => addr.to_string(),
        },
        None => addr.to_string(),
    };
    if let Ok(v) = HeaderValue::from_str(&new_value) {
        headers.insert(xff, v);
    }
}

/// Set `name` to `value`, replacing any prior value.
pub fn set_single(headers: &mut HeaderMap, name: HeaderName, value: &str) {
    if let Ok(v) = HeaderValue::from_str(value) {
        headers.insert(name, v);
    }
}

/// Remove every header whose name starts with `INTERNAL_HEADER_PREFIX`
/// (case-insensitive). Mutates in place. Returns the number of header
/// entries removed for structured logging.
pub fn strip_internal_headers(headers: &mut HeaderMap) -> usize {
    let to_remove: Vec<HeaderName> = headers
        .keys()
        .filter(|n| is_internal_header(n))
        .cloned()
        .collect();
    let mut removed = 0usize;
    for name in to_remove {
        // `remove` returns the first value; multi-valued internal headers are
        // not expected in practice but we drain them all for safety.
        while headers.remove(&name).is_some() {
            removed += 1;
        }
    }
    removed
}

/// One parsed network in [`TrustedGatewayCidrs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrustedCidr {
    V4 { network: u32, prefix: u8 },
    V6 { network: u128, prefix: u8 },
}

/// Peer networks whose `X-Forwarded-Proto` is honored as the browser-facing
/// scheme. Mirrors Python's `HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS` parser
/// (`headroom/proxy/forwarded_policy.py`): comma-separated IPv4/IPv6 CIDRs,
/// host bits masked, bare addresses treated as `/32` or `/128`, empty
/// entries skipped, malformed entries rejected.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrustedGatewayCidrs(Vec<TrustedCidr>);

impl TrustedGatewayCidrs {
    /// Parse a comma-separated CIDR list. Empty / whitespace returns empty.
    pub fn parse(raw: &str) -> Result<Self, String> {
        if raw.trim().is_empty() {
            return Ok(Self(Vec::new()));
        }
        let mut networks = Vec::new();
        for chunk in raw.split(',') {
            let entry = chunk.trim();
            if entry.is_empty() {
                continue;
            }
            networks.push(parse_cidr_entry(entry)?);
        }
        Ok(Self(networks))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// True when `peer` is inside any configured network. IPv4-mapped IPv6
    /// peers are normalized to IPv4, matching Python's `normalize_ip`.
    pub fn contains(&self, peer: IpAddr) -> bool {
        let peer = peer.to_canonical();
        self.0.iter().any(|cidr| cidr.contains(peer))
    }
}

impl std::str::FromStr for TrustedGatewayCidrs {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::parse(raw)
    }
}

fn parse_cidr_entry(entry: &str) -> Result<TrustedCidr, String> {
    let (addr_str, prefix_str) = match entry.split_once('/') {
        Some((addr, prefix)) => (addr, Some(prefix)),
        None => (entry, None),
    };
    let addr: IpAddr = addr_str
        .parse()
        .map_err(|_| format!("invalid trusted gateway CIDR entry `{entry}`"))?;
    match addr {
        IpAddr::V4(addr) => {
            let prefix = parse_cidr_prefix_v4(entry, prefix_str)?;
            Ok(TrustedCidr::V4 {
                network: u32::from(addr) & subnet_mask_v4(prefix),
                prefix,
            })
        }
        IpAddr::V6(addr) => {
            let prefix = parse_cidr_prefix(entry, prefix_str, 128)?;
            Ok(TrustedCidr::V6 {
                network: u128::from(addr) & subnet_mask_v6(prefix),
                prefix,
            })
        }
    }
}

fn parse_cidr_prefix(entry: &str, raw: Option<&str>, max: u8) -> Result<u8, String> {
    let Some(raw) = raw else {
        return Ok(max);
    };
    match raw.parse::<u8>() {
        Ok(prefix) if prefix <= max => Ok(prefix),
        _ => Err(format!("invalid trusted gateway CIDR entry `{entry}`")),
    }
}

/// IPv4 prefix accepts a decimal length or a contiguous dotted netmask
/// (`255.255.255.0`) or hostmask (`0.0.0.255`), matching Python's
/// `ipaddress.ip_network`. Noncontiguous masks are rejected.
fn parse_cidr_prefix_v4(entry: &str, raw: Option<&str>) -> Result<u8, String> {
    let Some(raw) = raw else {
        return Ok(32);
    };
    if raw.contains('.') {
        let invalid = || format!("invalid trusted gateway CIDR entry `{entry}`");
        let mask = raw.parse::<Ipv4Addr>().map_err(|_| invalid())?;
        let bits = u32::from(mask);
        let prefix = bits.leading_ones() as u8;
        if bits == subnet_mask_v4(prefix) {
            return Ok(prefix);
        }
        let host_bits = !bits;
        let prefix = host_bits.leading_ones() as u8;
        if host_bits == subnet_mask_v4(prefix) {
            return Ok(prefix);
        }
        return Err(invalid());
    }
    parse_cidr_prefix(entry, Some(raw), 32)
}

fn subnet_mask_v4(prefix: u8) -> u32 {
    if prefix == 0 {
        0
    } else {
        u32::MAX << (32 - u32::from(prefix))
    }
}

fn subnet_mask_v6(prefix: u8) -> u128 {
    if prefix == 0 {
        0
    } else {
        u128::MAX << (128 - u32::from(prefix))
    }
}

impl TrustedCidr {
    fn contains(self, peer: IpAddr) -> bool {
        match (self, peer) {
            (TrustedCidr::V4 { network, prefix }, IpAddr::V4(addr)) => {
                u32::from(addr) & subnet_mask_v4(prefix) == network
            }
            (TrustedCidr::V6 { network, prefix }, IpAddr::V6(addr)) => {
                u128::from(addr) & subnet_mask_v6(prefix) == network
            }
            _ => false,
        }
    }
}

/// Effective browser-facing scheme for a request from a loopback peer or a
/// configured trusted gateway CIDR: a TLS terminator (Caddy, nginx, or an
/// off-host gateway) sets `X-Forwarded-Proto`. Any other peer gets `http`,
/// regardless of a client-supplied header.
pub fn forwarded_proto_for_peer(
    headers: &HeaderMap,
    peer: IpAddr,
    trusted_gateway_cidrs: &TrustedGatewayCidrs,
) -> &'static str {
    let peer = peer.to_canonical();
    if peer.is_loopback() || trusted_gateway_cidrs.contains(peer) {
        local_forwarded_proto(headers)
    } else {
        "http"
    }
}

/// Effective browser-facing scheme for a trusted request: a TLS terminator
/// (Caddy, nginx) sets `X-Forwarded-Proto`; anything else falls back to
/// `http`. Callers must establish peer trust first.
pub fn local_forwarded_proto(headers: &HeaderMap) -> &'static str {
    let Some(raw) = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
    else {
        return "http";
    };
    let first = raw.split(',').next().unwrap_or("").trim();
    if first.eq_ignore_ascii_case("https") {
        "https"
    } else {
        "http"
    }
}

/// Build a fresh HeaderMap suitable for forwarding to the upstream:
///   - hop-by-hop and connection-listed headers stripped
///   - Host/Content-Length removed (rebuilt by client)
///   - X-Forwarded-For appended
///   - X-Forwarded-Proto, X-Forwarded-Host set
///   - X-Request-Id ensured
///   - When `strip_internal == true`, `x-headroom-*` headers stripped
///     (PR-A5, fixes P5-49). Operators can disable via
///     `HEADROOM_PROXY_STRIP_INTERNAL_HEADERS=disabled` for diagnostic
///     shadow tracing.
pub fn build_forward_request_headers(
    incoming: &HeaderMap,
    client_addr: IpAddr,
    forwarded_proto: &str,
    forwarded_host: Option<&str>,
    request_id: &str,
    strip_internal: bool,
) -> HeaderMap {
    let connection_listed = connection_listed_headers(incoming);
    let mut out = HeaderMap::new();
    for (name, value) in incoming.iter() {
        if is_request_drop(name) {
            continue;
        }
        if connection_listed.iter().any(|h| h == name.as_str()) {
            continue;
        }
        if strip_internal && is_internal_header(name) {
            continue;
        }
        out.append(name.clone(), value.clone());
    }
    append_xff(&mut out, client_addr);
    set_single(
        &mut out,
        HeaderName::from_static("x-forwarded-proto"),
        forwarded_proto,
    );
    if let Some(host) = forwarded_host {
        set_single(&mut out, HeaderName::from_static("x-forwarded-host"), host);
    }
    set_single(
        &mut out,
        HeaderName::from_static("x-request-id"),
        request_id,
    );
    out
}

/// Filter the upstream response headers before passing to the client.
pub fn filter_response_headers(incoming: &HeaderMap) -> HeaderMap {
    let connection_listed = connection_listed_headers(incoming);
    let mut out = HeaderMap::new();
    for (name, value) in incoming.iter() {
        if is_response_drop(name) {
            continue;
        }
        if connection_listed.iter().any(|h| h == name.as_str()) {
            continue;
        }
        out.append(name.clone(), value.clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::header::HeaderValue;

    #[test]
    fn local_forwarded_proto_uses_valid_first_scheme() {
        let mut h = HeaderMap::new();
        assert_eq!(local_forwarded_proto(&h), "http");
        h.insert("x-forwarded-proto", HeaderValue::from_static("https"));
        assert_eq!(local_forwarded_proto(&h), "https");
        h.insert("x-forwarded-proto", HeaderValue::from_static("https, http"));
        assert_eq!(local_forwarded_proto(&h), "https");
        h.insert("x-forwarded-proto", HeaderValue::from_static("ftp"));
        assert_eq!(local_forwarded_proto(&h), "http");
    }

    #[test]
    fn trusted_gateway_cidrs_parse_and_match() {
        let empty = TrustedGatewayCidrs::parse("").unwrap();
        assert!(empty.is_empty());
        assert!(TrustedGatewayCidrs::parse("  , ").unwrap().is_empty());

        let cidrs =
            TrustedGatewayCidrs::parse(" 10.0.0.0/8 ,172.16.0.1/12, fd00::/8, 192.0.2.7 ").unwrap();
        assert!(cidrs.contains("10.1.2.3".parse().unwrap()));
        assert!(cidrs.contains("172.16.5.6".parse().unwrap()));
        assert!(cidrs.contains("fd00::beef".parse().unwrap()));
        assert!(cidrs.contains("192.0.2.7".parse().unwrap()));
        assert!(!cidrs.contains("192.0.2.8".parse().unwrap()));
        assert!(!cidrs.contains("8.8.8.8".parse().unwrap()));
        // IPv4-mapped IPv6 peers normalize to IPv4.
        assert!(cidrs.contains("::ffff:10.0.0.1".parse().unwrap()));

        let v4_only = TrustedGatewayCidrs::parse("10.0.0.0/8").unwrap();
        assert!(!v4_only.contains("fd00::1".parse().unwrap()));
        let v6_only = TrustedGatewayCidrs::parse("fd00::/8").unwrap();
        assert!(v6_only.contains("fd00::1".parse().unwrap()));
        assert!(!v6_only.contains("10.0.0.1".parse().unwrap()));

        // Dotted netmasks and hostmasks match Python's ip_network parsing.
        let masked = TrustedGatewayCidrs::parse(
            "192.0.2.5/255.255.255.0, 198.51.100.7/0.0.0.255, 203.0.113.5/255.255.255.255",
        )
        .unwrap();
        assert!(masked.contains("192.0.2.99".parse().unwrap()));
        assert!(!masked.contains("192.0.3.1".parse().unwrap()));
        assert!(masked.contains("198.51.100.200".parse().unwrap()));
        assert!(masked.contains("203.0.113.5".parse().unwrap()));
        assert!(!masked.contains("203.0.113.6".parse().unwrap()));
    }

    #[test]
    fn trusted_gateway_cidrs_reject_malformed_entries() {
        for bad in [
            "not-a-cidr",
            "10.0.0.0/33",
            "10.0.0.0/-1",
            "10.0.0.0/8/9",
            "fd00::/129",
            "10.0.0.0/8,not-a-cidr",
            "192.0.2.5/255.0.255.0",
            "192.0.2.5/0.255.255.0",
            "192.0.2.5/255.255.255.256",
        ] {
            assert!(
                TrustedGatewayCidrs::parse(bad).is_err(),
                "expected error for {bad}"
            );
        }
    }

    #[test]
    fn forwarded_proto_honors_only_loopback_or_trusted_gateway() {
        let mut h = HeaderMap::new();
        h.insert("x-forwarded-proto", HeaderValue::from_static("https"));
        let trusted = TrustedGatewayCidrs::parse("203.0.113.0/24").unwrap();
        let loopback: IpAddr = "127.0.0.1".parse().unwrap();
        let gateway: IpAddr = "203.0.113.9".parse().unwrap();
        let untrusted: IpAddr = "198.51.100.7".parse().unwrap();
        let mapped_gateway: IpAddr = "::ffff:203.0.113.9".parse().unwrap();

        assert_eq!(forwarded_proto_for_peer(&h, loopback, &trusted), "https");
        assert_eq!(forwarded_proto_for_peer(&h, gateway, &trusted), "https");
        assert_eq!(
            forwarded_proto_for_peer(&h, mapped_gateway, &trusted),
            "https"
        );
        assert_eq!(forwarded_proto_for_peer(&h, untrusted, &trusted), "http");
        // With no configured CIDRs only loopback is trusted.
        assert_eq!(
            forwarded_proto_for_peer(&h, gateway, &TrustedGatewayCidrs::default()),
            "http"
        );
        // Sanitization still applies to a trusted gateway.
        h.insert(
            "x-forwarded-proto",
            HeaderValue::from_static(" HTTPS , http"),
        );
        assert_eq!(forwarded_proto_for_peer(&h, gateway, &trusted), "https");
        h.insert("x-forwarded-proto", HeaderValue::from_static("ftp"));
        assert_eq!(forwarded_proto_for_peer(&h, gateway, &trusted), "http");
    }

    #[test]
    fn hop_by_hop_detection() {
        assert!(is_hop_by_hop(&HeaderName::from_static("connection")));
        assert!(is_hop_by_hop(&HeaderName::from_static("transfer-encoding")));
        assert!(is_hop_by_hop(&HeaderName::from_static("upgrade")));
        assert!(!is_hop_by_hop(&HeaderName::from_static("authorization")));
    }

    #[test]
    fn xff_appends() {
        let mut h = HeaderMap::new();
        h.insert("x-forwarded-for", HeaderValue::from_static("1.2.3.4"));
        append_xff(&mut h, "5.6.7.8".parse().unwrap());
        assert_eq!(h.get("x-forwarded-for").unwrap(), "1.2.3.4, 5.6.7.8");
    }

    #[test]
    fn connection_listed_strip() {
        let mut h = HeaderMap::new();
        h.insert("connection", HeaderValue::from_static("close, x-foo"));
        h.insert("x-foo", HeaderValue::from_static("bar"));
        h.insert("x-keep", HeaderValue::from_static("yes"));
        let listed = connection_listed_headers(&h);
        assert!(listed.contains(&"x-foo".to_string()));
        assert!(listed.contains(&"close".to_string()));
    }

    #[test]
    fn internal_header_detected_case_insensitive() {
        assert!(is_internal_header(&HeaderName::from_static(
            "x-headroom-bypass"
        )));
        // HeaderName normalizes to lowercase internally, so any cased input
        // ends up matching the lowercase prefix.
        assert!(is_internal_header(
            &HeaderName::from_bytes(b"X-Headroom-Mode").unwrap()
        ));
        assert!(is_internal_header(
            &HeaderName::from_bytes(b"X-HEADROOM-FOO").unwrap()
        ));
        assert!(!is_internal_header(&HeaderName::from_static(
            "x-request-id"
        )));
        assert!(!is_internal_header(&HeaderName::from_static(
            "authorization"
        )));
    }

    #[test]
    fn strip_internal_headers_removes_only_internal_prefix() {
        let mut h = HeaderMap::new();
        h.insert("authorization", HeaderValue::from_static("Bearer x"));
        h.insert("x-headroom-bypass", HeaderValue::from_static("true"));
        h.insert("x-headroom-mode", HeaderValue::from_static("passthrough"));
        h.insert("x-request-id", HeaderValue::from_static("req-1"));
        let removed = strip_internal_headers(&mut h);
        assert_eq!(removed, 2);
        assert!(h.get("x-headroom-bypass").is_none());
        assert!(h.get("x-headroom-mode").is_none());
        assert!(h.get("authorization").is_some());
        assert!(h.get("x-request-id").is_some());
    }

    #[test]
    fn build_forward_strips_internal_when_enabled() {
        let mut incoming = HeaderMap::new();
        incoming.insert("authorization", HeaderValue::from_static("Bearer x"));
        incoming.insert("x-headroom-bypass", HeaderValue::from_static("true"));
        let out = build_forward_request_headers(
            &incoming,
            "127.0.0.1".parse().unwrap(),
            "http",
            Some("h"),
            "req-1",
            true,
        );
        assert!(out.get("authorization").is_some());
        assert!(out.get("x-headroom-bypass").is_none());
    }

    #[test]
    fn build_forward_keeps_internal_when_disabled() {
        let mut incoming = HeaderMap::new();
        incoming.insert("authorization", HeaderValue::from_static("Bearer x"));
        incoming.insert("x-headroom-bypass", HeaderValue::from_static("true"));
        let out = build_forward_request_headers(
            &incoming,
            "127.0.0.1".parse().unwrap(),
            "http",
            Some("h"),
            "req-1",
            false,
        );
        assert!(out.get("authorization").is_some());
        assert!(out.get("x-headroom-bypass").is_some());
    }
}
