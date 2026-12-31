//! Same-origin check for browser requests relayed for a remote caller.
//!
//! The front replaces a remote caller's `Host` with
//! [`NON_LOCAL_HOST`](crate::inbound_auth::NON_LOCAL_HOST), so the Python
//! proxy can no longer compare a page's origin with the address the browser
//! used and refuses every request that carries browser provenance. The front
//! still knows that address, so it makes the comparison and, for a verified
//! request only, drops the provenance headers it has already judged. Nothing
//! is added: a "verified" header could be forged by any page or caller where
//! no token is configured, while a request without provenance has only the
//! standing any remote command-line client has.

use std::convert::Infallible;
use std::str::FromStr;

use http::header::{HeaderMap, ORIGIN, REFERER};
use url::{Host, Origin, Url};

/// Headers a browser sets that the Python gate judges
/// (`_has_browser_provenance` in `headroom/proxy/server.py`, and `Origin`).
const PROVENANCE_HEADERS: [&str; 6] = [
    "origin",
    "referer",
    "sec-fetch-site",
    "sec-fetch-mode",
    "sec-fetch-dest",
    "sec-fetch-user",
];

/// Origins listed in `HEADROOM_WS_ORIGINS` / `HEADROOM_CORS_ORIGINS`. As in
/// the Python proxy, `*` and unparsable entries list nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrustedBrowserOrigins(Vec<Origin>);

impl TrustedBrowserOrigins {
    pub fn from_lists(lists: &[&str]) -> Self {
        Self(
            lists
                .iter()
                .flat_map(|list| list.split(','))
                .filter_map(|entry| http_origin(entry.trim()))
                .collect(),
        )
    }
}

impl FromStr for TrustedBrowserOrigins {
    type Err = Infallible;

    fn from_str(list: &str) -> Result<Self, Self::Err> {
        Ok(Self::from_lists(&[list]))
    }
}

fn http_origin(value: &str) -> Option<Origin> {
    let url = Url::parse(value).ok()?;
    matches!(url.scheme(), "http" | "https").then(|| url.origin())
}

/// The origin a browser that sent `host` over `scheme` was addressing, when
/// that authority cannot be a rebound name: an IP literal, or a listed origin.
fn trusted_own_origin(scheme: &str, host: &str, listed: &TrustedBrowserOrigins) -> Option<Origin> {
    // Only an authority: nothing that would parse as userinfo or a path.
    if host.contains(['/', '\\', '@', '?', '#']) {
        return None;
    }
    let url = Url::parse(&format!("{scheme}://{host}")).ok()?;
    let origin = url.origin();
    let ip_literal = matches!(url.host(), Some(Host::Ipv4(_) | Host::Ipv6(_)));
    (ip_literal || listed.0.contains(&origin)).then_some(origin)
}

/// Drop the provenance headers from `headers` when they show a page served
/// from this proxy itself, reached as `host` over `scheme`. Every provenance
/// header present must agree; otherwise all are left for the upstream to judge.
pub(crate) fn drop_verified_provenance(
    headers: &mut HeaderMap,
    scheme: &str,
    host: Option<&str>,
    listed: &TrustedBrowserOrigins,
) {
    let Some(own) = host.and_then(|h| trusted_own_origin(scheme, h, listed)) else {
        return;
    };
    let mut claims = 0;
    for value in headers.get_all("sec-fetch-site") {
        if value != "same-origin" {
            return;
        }
        claims += 1;
    }
    for name in [ORIGIN, REFERER] {
        for value in headers.get_all(name) {
            if value.to_str().ok().and_then(http_origin).as_ref() != Some(&own) {
                return;
            }
            claims += 1;
        }
    }
    if claims > 0 {
        for name in PROVENANCE_HEADERS {
            headers.remove(name);
        }
    }
}
