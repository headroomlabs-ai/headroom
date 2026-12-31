//! The front relay proof never goes through an outbound proxy.
//!
//! Its own test binary because it sets the process-wide proxy environment
//! before the upstream clients are built: a request carrying
//! `X-Headroom-Front-Proof` must reach the configured upstream directly,
//! while every other request keeps honoring `HTTP_PROXY` as before.

use std::net::SocketAddr;

use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode};
use headroom_proxy::inbound_auth::{ProxyToken, RELAY_PROOF_HEADER};
use headroom_proxy::{build_app, AppState, Config};
use tower::util::ServiceExt;
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

const TOKEN: &str = "s3cret-token";

async fn answering(body: &'static str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_string(body))
        .mount(&server)
        .await;
    server
}

#[tokio::test]
async fn proof_bearing_requests_bypass_the_environment_proxy() {
    let upstream = answering("upstream").await;
    let outbound_proxy = answering("proxy").await;
    for name in ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"] {
        std::env::set_var(name, outbound_proxy.uri());
    }
    for name in ["NO_PROXY", "no_proxy"] {
        std::env::remove_var(name);
    }

    let mut config = Config::for_test(upstream.uri().parse().unwrap());
    config.proxy_token = ProxyToken::new(TOKEN);
    config.python_upstream = true;
    let app = build_app(AppState::new(config).unwrap());
    let request = |peer: &str, token: Option<&str>| {
        let mut builder = Request::builder()
            .method("GET")
            .uri("/v1/models")
            .header("host", "127.0.0.1:8787");
        if let Some(token) = token {
            builder = builder.header("x-headroom-proxy-token", token);
        }
        let mut req = builder.body(Body::empty()).unwrap();
        let addr: SocketAddr = peer.parse().unwrap();
        req.extensions_mut().insert(ConnectInfo(addr));
        req
    };

    // An authenticated caller, remote or local: relayed with the proof,
    // straight to the upstream.
    for peer in ["203.0.113.7:40000", "127.0.0.1:40000"] {
        let resp = app
            .clone()
            .oneshot(request(peer, Some(TOKEN)))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }
    let direct = upstream.received_requests().await.unwrap();
    assert_eq!(direct.len(), 2);
    assert!(direct
        .iter()
        .all(|r| r.headers.get(RELAY_PROOF_HEADER).is_some()));
    assert!(outbound_proxy.received_requests().await.unwrap().is_empty());

    // A local caller without the token carries no proof, so the generic client and its
    // environment proxy are unchanged.
    let resp = app.oneshot(request("127.0.0.1:40000", None)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let proxied = outbound_proxy.received_requests().await.unwrap();
    assert_eq!(proxied.len(), 1);
    assert!(proxied[0].headers.get(RELAY_PROOF_HEADER).is_none());
    assert_eq!(upstream.received_requests().await.unwrap().len(), 2);
}
