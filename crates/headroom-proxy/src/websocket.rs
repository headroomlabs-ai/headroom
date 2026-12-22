//! WebSocket reverse-proxy handler.
//!
//! Accepts a client upgrade via axum, opens a tungstenite connection to the
//! upstream (rewriting scheme http->ws / https->wss), and bidirectionally
//! pumps messages until either side closes.

use std::net::SocketAddr;

use axum::body::Body;
use axum::extract::ws::{CloseFrame, Message as AxMsg, WebSocket, WebSocketUpgrade};
use axum::http::{HeaderName, HeaderValue, Request, Response};
use axum::response::IntoResponse;
use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::CloseFrame as TgCloseFrame;
use tokio_tungstenite::tungstenite::Message as TgMsg;

use crate::headers::build_forward_request_headers;
use crate::proxy::{join_upstream_path, AppState};

/// Entry point invoked from the catch-all when an upgrade is detected.
pub async fn ws_handler(
    ws: WebSocketUpgrade,
    state: AppState,
    client_addr: SocketAddr,
    req: Request<Body>,
) -> Response<Body> {
    let request_id = req
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

    // Build the upstream WS URL.
    // A rejected path (dot segments, backslash) is the client's fault and
    // maps to 400; a bad upstream scheme is the operator's and maps to 502.
    let upstream_url = match build_upstream_ws_url(&state.config.upstream, req.uri()) {
        Ok(u) => u,
        Err(e) => {
            tracing::warn!(error = %e, "failed to build upstream ws url");
            return e.into_response();
        }
    };

    // Build forwarded headers (drop hop-by-hop EXCEPT Upgrade/Connection — but
    // tungstenite generates its own; we forward only the user-meaningful ones
    // such as Authorization, Sec-WebSocket-Protocol, etc.).
    let forwarded_host = req
        .headers()
        .get(http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());

    let non_local = req
        .extensions()
        .get::<crate::inbound_auth::NonLocalCaller>()
        .is_some();
    let forwarded_proto = if client_addr.ip().to_canonical().is_loopback() {
        crate::headers::local_forwarded_proto(req.headers())
    } else {
        "http"
    };
    // Local browser requests relayed to the Python proxy keep the authority
    // the browser addressed so its same-origin WS check sees Origin == Host.
    let browser_host = if !non_local && state.config.python_upstream {
        req.headers().get(http::header::HOST).cloned()
    } else {
        None
    };

    // PR-A5: same strip policy as the HTTP path — operators flip both
    // simultaneously via the single `Config::strip_internal_headers` knob.
    let strip_internal_ws = state.config.strip_internal_headers.is_enabled();
    let mut forward_headers = build_forward_request_headers(
        req.headers(),
        client_addr.ip(),
        forwarded_proto,
        forwarded_host.as_deref(),
        &request_id,
        strip_internal_ws,
    );
    // Same relay identity as the HTTP path, but not the reserved relay Host:
    // tungstenite sets the upstream's own Host, so the marker is what tells
    // the Python proxy this caller is not local.
    crate::inbound_auth::insert_relay_identity(
        &mut forward_headers,
        req.extensions(),
        &state.config.upstream,
        state.config.python_upstream,
    );
    // Sec-WebSocket-Protocol must be propagated for subprotocol negotiation.
    let subprotocols: Option<String> = req
        .headers()
        .get("sec-websocket-protocol")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());

    let path = req.uri().path().to_string();
    ws.on_upgrade(move |client_ws| async move {
        if let Err(e) = run_ws_pump(
            client_ws,
            upstream_url,
            forward_headers,
            browser_host,
            subprotocols,
            request_id,
            path,
        )
        .await
        {
            tracing::warn!(error = %e, "websocket pump ended with error");
        }
    })
}

fn build_upstream_ws_url(
    base: &url::Url,
    req_uri: &http::Uri,
) -> Result<url::Url, crate::ProxyError> {
    let mut joined = base.clone();
    let new_scheme = match joined.scheme() {
        "http" => "ws",
        "https" => "wss",
        "ws" | "wss" => "ws", // already WS; set_scheme is a no-op but keeps it uniform
        other => {
            return Err(crate::ProxyError::InvalidUpstream(format!(
                "unsupported upstream scheme: {other}"
            )))
        }
    };
    joined
        .set_scheme(new_scheme)
        .map_err(|()| crate::ProxyError::InvalidUpstream("failed to set ws scheme".to_string()))?;
    join_upstream_path(&joined, req_uri.path(), req_uri.query())
}

async fn run_ws_pump(
    client_ws: WebSocket,
    upstream_url: url::Url,
    forward_headers: http::HeaderMap,
    browser_host: Option<HeaderValue>,
    subprotocols: Option<String>,
    request_id: String,
    path: String,
) -> Result<(), String> {
    // Build the upstream handshake request manually so we can inject headers.
    let mut req = upstream_url
        .as_str()
        .into_client_request()
        .map_err(|e| format!("ws into_client_request: {e}"))?;
    {
        let h = req.headers_mut();
        // Tungstenite will set Host, Upgrade, Connection, Sec-WebSocket-Key,
        // Sec-WebSocket-Version itself. We add user-meaningful pass-throughs.
        for (name, value) in forward_headers.iter() {
            // Skip headers tungstenite manages.
            let n = name.as_str().to_ascii_lowercase();
            if matches!(
                n.as_str(),
                "host"
                    | "upgrade"
                    | "connection"
                    | "sec-websocket-key"
                    | "sec-websocket-version"
                    | "sec-websocket-extensions"
                    | "content-length"
            ) {
                continue;
            }
            h.append(name, value.clone());
        }
        if let Some(host) = browser_host {
            h.insert(http::header::HOST, host);
        }
        if let Some(sp) = subprotocols {
            if let Ok(v) = HeaderValue::from_str(&sp) {
                h.insert(HeaderName::from_static("sec-websocket-protocol"), v);
            }
        }
    }

    // Explicit TLS config: corporate roots (OS store + HEADROOM_CA_BUNDLE) and
    // a named crypto provider. tokio-tungstenite's default path calls
    // `rustls::ClientConfig::builder()`, which panics in this binary because
    // two rustls providers are compiled in.
    let connector = tokio_tungstenite::Connector::Rustls(crate::tls::websocket_tls_config());
    let (upstream_ws, _resp) =
        tokio_tungstenite::connect_async_tls_with_config(req, None, false, Some(connector))
            .await
            .map_err(|e| format!("upstream ws connect: {e}"))?;

    let (mut upstream_sink, mut upstream_stream) = upstream_ws.split();
    let (mut client_sink, mut client_stream) = client_ws.split();

    tracing::info!(
        request_id = %request_id,
        path = %path,
        protocol = "ws",
        upstream = %upstream_url,
        "ws session opened"
    );

    // Each direction runs in its own task. We use a cancel token so that when
    // either side closes/errors, the other is aborted immediately rather than
    // blocking forever on next().await (the half-close hang bug).
    let cancel = tokio_util::sync::CancellationToken::new();
    let cancel_c2u = cancel.clone();
    let cancel_u2c = cancel.clone();

    // Pump client -> upstream.
    let c2u = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = cancel_c2u.cancelled() => break,
                msg = client_stream.next() => {
                    let Some(msg) = msg else { break };
                    let m = match msg { Ok(m) => m, Err(_) => break };
                    let tg = match ax_to_tg(m) { Some(tg) => tg, None => continue };
                    let close = matches!(tg, TgMsg::Close(_));
                    if upstream_sink.send(tg).await.is_err() { break; }
                    if close { break; }
                }
            }
        }
        let _ = upstream_sink.close().await;
        cancel_c2u.cancel();
    });

    // Pump upstream -> client.
    let u2c = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = cancel_u2c.cancelled() => break,
                msg = upstream_stream.next() => {
                    let Some(msg) = msg else { break };
                    let m = match msg { Ok(m) => m, Err(_) => break };
                    let ax = match tg_to_ax(m) { Some(ax) => ax, None => continue };
                    let close = matches!(ax, AxMsg::Close(_));
                    if client_sink.send(ax).await.is_err() { break; }
                    if close { break; }
                }
            }
        }
        let _ = client_sink.close().await;
        cancel_u2c.cancel();
    });

    let _ = tokio::join!(c2u, u2c);
    tracing::info!(request_id = %request_id, path = %path, protocol = "ws", "ws session closed");
    Ok(())
}

fn ax_to_tg(m: AxMsg) -> Option<TgMsg> {
    Some(match m {
        AxMsg::Text(t) => TgMsg::Text(t.to_string().into()),
        AxMsg::Binary(b) => TgMsg::Binary(b.to_vec().into()),
        AxMsg::Ping(p) => TgMsg::Ping(p.to_vec().into()),
        AxMsg::Pong(p) => TgMsg::Pong(p.to_vec().into()),
        AxMsg::Close(Some(cf)) => TgMsg::Close(Some(TgCloseFrame {
            code: tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::from(cf.code),
            reason: cf.reason.to_string().into(),
        })),
        AxMsg::Close(None) => TgMsg::Close(None),
    })
}

fn tg_to_ax(m: TgMsg) -> Option<AxMsg> {
    Some(match m {
        TgMsg::Text(t) => AxMsg::Text(t.as_str().to_string().into()),
        TgMsg::Binary(b) => AxMsg::Binary(b.to_vec().into()),
        TgMsg::Ping(p) => AxMsg::Ping(p.to_vec().into()),
        TgMsg::Pong(p) => AxMsg::Pong(p.to_vec().into()),
        TgMsg::Close(Some(cf)) => AxMsg::Close(Some(CloseFrame {
            code: cf.code.into(),
            reason: cf.reason.to_string().into(),
        })),
        TgMsg::Close(None) => AxMsg::Close(None),
        TgMsg::Frame(_) => return None,
    })
}
