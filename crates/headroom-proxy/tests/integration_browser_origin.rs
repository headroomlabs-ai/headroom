//! Regression: a local browser relayed to the Python proxy keeps the
//! authority (Host and effective scheme) it addressed, over HTTP and WS.

mod common;

use std::net::SocketAddr;
use std::time::Duration;

use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode};
use common::{start_proxy_with, ProxyHandle};
use headroom_proxy::{build_app, AppState, Config};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tower::util::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn settings_upstream() -> MockServer {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/settings"))
        .respond_with(ResponseTemplate::new(200).set_body_string(r#"{"ok":true}"#))
        .mount(&upstream)
        .await;
    upstream
}

async fn post_settings(proxy: &ProxyHandle, headers: &[(&str, &str)]) {
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut request = client
        .post(format!("{}/settings", proxy.url()))
        .header("content-type", "application/json");
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let response = request.body(r#"{"values":{}}"#).send().await.unwrap();
    assert_eq!(response.status(), 200);
}

#[tokio::test]
async fn local_browser_settings_save_keeps_front_authority() {
    let upstream = settings_upstream().await;
    let proxy = start_proxy_with(&upstream.uri(), |c| c.python_upstream = true).await;
    let front_host = format!("127.0.0.1:{}", proxy.addr.port());
    let origin = format!("http://{front_host}");

    post_settings(&proxy, &[("origin", &origin)]).await;

    let seen = upstream.received_requests().await.unwrap();
    assert_eq!(seen.len(), 1);
    let host = seen[0].headers.get("host").unwrap().to_str().unwrap();
    assert_eq!(host, front_host);
    assert_eq!(
        seen[0].headers.get("origin").unwrap().to_str().unwrap(),
        origin
    );
    assert_eq!(
        seen[0]
            .headers
            .get("x-forwarded-proto")
            .unwrap()
            .to_str()
            .unwrap(),
        "http"
    );
    assert_eq!(format!("http://{host}"), origin);
    let backend_uri = upstream.uri();
    let backend_host = backend_uri.strip_prefix("http://").unwrap();
    assert_ne!(front_host, backend_host);
    proxy.shutdown().await;
}

#[tokio::test]
async fn local_tls_terminator_scheme_and_loopback_host_are_relayed() {
    let upstream = settings_upstream().await;
    let proxy = start_proxy_with(&upstream.uri(), |c| c.python_upstream = true).await;

    post_settings(
        &proxy,
        &[
            ("host", "localhost"),
            ("origin", "https://localhost"),
            ("x-forwarded-proto", "https"),
        ],
    )
    .await;

    let seen = upstream.received_requests().await.unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].headers.get("host").unwrap(), "localhost");
    assert_eq!(
        seen[0].headers.get("origin").unwrap().to_str().unwrap(),
        "https://localhost"
    );
    assert_eq!(
        seen[0]
            .headers
            .get("x-forwarded-proto")
            .unwrap()
            .to_str()
            .unwrap(),
        "https"
    );
    proxy.shutdown().await;
}

/// Send an HTTPS browser request from `peer` through the HTTP forwarder and
/// return the `X-Forwarded-Proto` value the upstream received.
async fn forwarded_proto_from_peer(peer: &str, trusted_gateway_cidrs: Option<&str>) -> String {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_string(r#"{"ok":true}"#))
        .mount(&upstream)
        .await;
    let mut config = Config::for_test(upstream.uri().parse().unwrap());
    config.python_upstream = true;
    if let Some(cidrs) = trusted_gateway_cidrs {
        config.trusted_gateway_cidrs = cidrs.parse().unwrap();
    }
    let app = build_app(AppState::new(config).unwrap());
    let mut req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("host", "dash.example")
        .header("origin", "https://dash.example")
        .header("x-forwarded-proto", "https")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"model":"claude-sonnet-4-6","max_tokens":8,"messages":[]}"#,
        ))
        .unwrap();
    let addr: SocketAddr = peer.parse().unwrap();
    req.extensions_mut().insert(ConnectInfo(addr));
    let response = app.oneshot(req).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let seen = upstream.received_requests().await.unwrap();
    assert_eq!(seen.len(), 1);
    seen[0]
        .headers
        .get("x-forwarded-proto")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned()
}

#[tokio::test]
async fn trusted_gateway_peer_https_scheme_is_relayed() {
    assert_eq!(
        forwarded_proto_from_peer("203.0.113.9:40000", Some("203.0.113.0/24")).await,
        "https"
    );
}

#[tokio::test]
async fn untrusted_remote_peer_scheme_header_is_forced_to_http() {
    assert_eq!(
        forwarded_proto_from_peer("203.0.113.9:40000", Some("198.51.100.0/24")).await,
        "http"
    );
    assert_eq!(
        forwarded_proto_from_peer("203.0.113.9:40000", None).await,
        "http"
    );
}

/// Upstream that accepts one WebSocket handshake and reports its headers.
// tungstenite's handshake callback returns its own (large) error response type.
#[allow(clippy::result_large_err)]
async fn header_capturing_ws_upstream(
) -> (SocketAddr, tokio::sync::oneshot::Receiver<http::HeaderMap>) {
    use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut tx = Some(tx);
        let callback = |req: &Request, resp: Response| {
            if let Some(tx) = tx.take() {
                let _ = tx.send(req.headers().clone());
            }
            Ok(resp)
        };
        if let Ok(mut ws) = tokio_tungstenite::accept_hdr_async(stream, callback).await {
            let _ = ws.close(None).await;
        }
    });
    (addr, rx)
}

#[tokio::test]
async fn local_browser_websocket_keeps_front_authority() {
    let (upstream_addr, seen) = header_capturing_ws_upstream().await;
    let proxy = start_proxy_with(&format!("http://{upstream_addr}"), |c| {
        c.python_upstream = true;
    })
    .await;
    let front_host = format!("127.0.0.1:{}", proxy.addr.port());
    let origin = format!("http://{front_host}");

    let mut req = format!("{}/ws", proxy.ws_url())
        .into_client_request()
        .unwrap();
    req.headers_mut()
        .insert("origin", http::HeaderValue::from_str(&origin).unwrap());
    let _ = tokio_tungstenite::connect_async(req).await;

    let headers = tokio::time::timeout(Duration::from_secs(5), seen)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(headers.get("host").unwrap().to_str().unwrap(), front_host);
    assert_eq!(headers.get("origin").unwrap().to_str().unwrap(), origin);
    assert_eq!(
        headers.get("x-forwarded-proto").unwrap().to_str().unwrap(),
        "http"
    );
    assert_ne!(front_host, format!("127.0.0.1:{}", upstream_addr.port()));
    proxy.shutdown().await;
}

#[tokio::test]
async fn local_tls_terminator_scheme_and_host_are_relayed_on_websocket() {
    let (upstream_addr, seen) = header_capturing_ws_upstream().await;
    let proxy = start_proxy_with(&format!("http://{upstream_addr}"), |c| {
        c.python_upstream = true;
    })
    .await;

    let mut req = format!("{}/ws", proxy.ws_url())
        .into_client_request()
        .unwrap();
    req.headers_mut()
        .insert("host", http::HeaderValue::from_static("localhost"));
    req.headers_mut().insert(
        "origin",
        http::HeaderValue::from_static("https://localhost"),
    );
    req.headers_mut()
        .insert("x-forwarded-proto", http::HeaderValue::from_static("https"));
    let _ = tokio_tungstenite::connect_async(req).await;

    let headers = tokio::time::timeout(Duration::from_secs(5), seen)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(headers.get("host").unwrap(), "localhost");
    assert_eq!(
        headers.get("origin").unwrap().to_str().unwrap(),
        "https://localhost"
    );
    assert_eq!(
        headers.get("x-forwarded-proto").unwrap().to_str().unwrap(),
        "https"
    );
    proxy.shutdown().await;
}

const PROVENANCE: [&str; 6] = [
    "origin",
    "referer",
    "sec-fetch-site",
    "sec-fetch-mode",
    "sec-fetch-dest",
    "sec-fetch-user",
];

/// GET `path` from `peer` through a token-less front with a Python upstream,
/// returning the headers the upstream received.
async fn relayed_get(
    peer: &str,
    path_: &str,
    headers: &[(&str, &str)],
    configure: impl FnOnce(&mut Config),
) -> http::HeaderMap {
    let upstream = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path(path_))
        .respond_with(ResponseTemplate::new(200))
        .mount(&upstream)
        .await;
    let mut config = Config::for_test(upstream.uri().parse().unwrap());
    config.python_upstream = true;
    // Otherwise the front answers `/dashboard` itself.
    config.stats = false;
    configure(&mut config);
    let app = build_app(AppState::new(config).unwrap());
    let mut req = Request::builder().uri(path_);
    for (name, value) in headers {
        req = req.header(*name, *value);
    }
    let mut req = req.body(Body::empty()).unwrap();
    let addr: SocketAddr = peer.parse().unwrap();
    req.extensions_mut().insert(ConnectInfo(addr));
    let response = app.oneshot(req).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let seen = upstream.received_requests().await.unwrap();
    assert_eq!(seen.len(), 1);
    // Whatever the front decided about the page, the caller stays remote.
    assert_eq!(
        seen[0].headers.get("host").unwrap(),
        "headroom-remote.invalid"
    );
    assert_eq!(seen[0].headers.get("x-headroom-front-remote").unwrap(), "1");
    seen[0].headers.clone()
}

const REMOTE: &str = "203.0.113.9:40000";
const SCRIPT: &str = "/dashboard/static/alpine.min.js";

/// The Python half (which shapes load and which are refused) is
/// `test_rust_front_relay_loads_the_dashboard_and_refuses_unverified_pages`.
#[tokio::test]
async fn remote_dashboard_page_and_script_are_relayed_without_verified_provenance() {
    let navigation = [
        ("host", "192.0.2.5:8787"),
        ("sec-fetch-site", "none"),
        ("sec-fetch-mode", "navigate"),
    ];
    // A typed address is not a same-origin claim: passed on as sent.
    let page = relayed_get(REMOTE, "/dashboard", &navigation, |_| {}).await;
    assert_eq!(page.get("sec-fetch-mode").unwrap(), "navigate");

    let with_fetch_metadata = [
        ("host", "192.0.2.5:8787"),
        ("referer", "http://192.0.2.5:8787/dashboard"),
        ("sec-fetch-site", "same-origin"),
        ("sec-fetch-mode", "no-cors"),
        ("sec-fetch-dest", "script"),
    ];
    // Browsers omit Sec-Fetch-* on a plain-http page, leaving the Referer.
    let referer_only = [
        ("host", "192.0.2.5:8787"),
        ("referer", "http://192.0.2.5:8787/dashboard"),
    ];
    let own_origin = [
        ("host", "[2001:db8::5]:8787"),
        ("origin", "http://[2001:db8::5]:8787"),
    ];
    for headers in [&with_fetch_metadata[..], &referer_only, &own_origin] {
        let seen = relayed_get(REMOTE, SCRIPT, headers, |_| {}).await;
        for name in PROVENANCE {
            assert!(!seen.contains_key(name), "{name} relayed for {headers:?}");
        }
    }
}

#[tokio::test]
async fn unverified_page_keeps_its_provenance_for_the_python_gate() {
    let same_origin = ("sec-fetch-site", "same-origin");
    let ip = ("host", "192.0.2.5:8787");
    let cases: [&[(&str, &str)]; 8] = [
        // DNS rebinding: truly same-origin, under a name nobody listed. The
        // forged front headers change nothing.
        &[
            ("host", "evil.example:8787"),
            same_origin,
            ("origin", "http://evil.example:8787"),
            ("x-headroom-front-proof", "forged"),
            ("x-headroom-front-remote", "0"),
        ],
        &[("host", "headroom-remote.invalid"), same_origin],
        &[ip, ("sec-fetch-site", "cross-site")],
        &[ip, ("sec-fetch-site", "same-site")],
        &[ip, same_origin, ("origin", "http://192.0.2.5:3000")],
        &[ip, same_origin, ("origin", "https://192.0.2.5:8787")],
        &[ip, same_origin, ("origin", "null")],
        // Every copy of a repeated header must match.
        &[
            ip,
            same_origin,
            ("origin", "http://192.0.2.5:8787"),
            ("origin", "http://evil.example"),
        ],
    ];
    for headers in cases {
        let seen = relayed_get(REMOTE, SCRIPT, headers, |_| {}).await;
        for (name, _) in headers.iter().filter(|(n, _)| PROVENANCE.contains(n)) {
            assert!(seen.contains_key(*name), "{name} dropped for {headers:?}");
        }
        assert!(!seen.contains_key("x-headroom-front-proof"));
    }
}

#[tokio::test]
async fn hostname_dashboard_is_verified_only_when_its_origin_is_listed() {
    let headers = [
        ("host", "dash.example"),
        ("x-forwarded-proto", "https"),
        ("sec-fetch-site", "same-origin"),
    ];
    let seen = |origins: &'static str, cidrs: &'static str| async move {
        relayed_get(REMOTE, SCRIPT, &headers, |c| {
            c.trusted_browser_origins = origins.parse().unwrap();
            c.trusted_gateway_cidrs = cidrs.parse().unwrap();
        })
        .await
        .contains_key("sec-fetch-site")
    };
    assert!(!seen("*, https://dash.example", "203.0.113.0/24").await);
    assert!(seen("*", "203.0.113.0/24").await);
    assert!(seen("https://other.example", "203.0.113.0/24").await);
    // The scheme an untrusted peer claims is not the one it is judged by.
    assert!(seen("https://dash.example", "").await);
}

#[tokio::test]
async fn generic_backend_receives_browser_provenance_as_sent() {
    let origin = "http://192.0.2.5:8787";
    let headers = [
        ("host", "192.0.2.5:8787"),
        ("origin", origin),
        ("sec-fetch-site", "same-origin"),
    ];
    let seen = relayed_get(REMOTE, SCRIPT, &headers, |c| c.python_upstream = false).await;
    assert_eq!(seen.get("origin").unwrap(), origin);
    assert_eq!(seen.get("sec-fetch-site").unwrap(), "same-origin");
}
