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
