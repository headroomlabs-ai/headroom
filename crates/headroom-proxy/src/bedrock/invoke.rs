//! POST `/model/{model_id}/invoke` handler — Phase D PR-D1.
//!
//! # Pipeline
//!
//! 1. Extract `{model_id}` from the path. The Bedrock convention is
//!    `anthropic.claude-3-haiku-20240307-v1:0` — dot-separated
//!    `<vendor>.<model>-<date>-<rev>`.
//! 2. If the vendor is `anthropic`, parse the body as a Bedrock
//!    envelope (`{"anthropic_version": "...", ...rest}`) and run the
//!    live-zone Anthropic compression dispatcher over the body bytes.
//!    The dispatcher is the SAME one `/v1/messages` uses; Bedrock's
//!    body shape is just Anthropic-without-the-`model`-field.
//! 3. Re-emit the (possibly compressed) body with `anthropic_version`
//!    preserved as the first key.
//! 4. Build the upstream URL (`https://bedrock-runtime.{region}.amazonaws.com/model/{model}/invoke`
//!    or operator override).
//! 5. Sign the (post-compression) body bytes with AWS SigV4. Sign
//!    over `host`, `x-amz-date`, `x-amz-content-sha256` plus any
//!    extra headers (`content-type`, `accept`).
//! 6. Forward to Bedrock; stream the response back to the client.
//!
//! # Failure modes
//!
//! - **Missing credentials**: log
//!   `event=bedrock_credentials_missing` at WARN, return `500` with
//!   a JSON error body. NEVER forwards an unsigned request.
//! - **Credentials refresh failure** (the provider errors when the
//!   cached credentials are near expiry, or when none have been
//!   resolved yet since startup): log
//!   `event=bedrock_credentials_refresh_failed`, return `500`.
//! - **Envelope parse failure**: log `event=bedrock_envelope_parse_error`,
//!   pass the bytes through unchanged. Bedrock will reject anyway,
//!   but the failure is the customer's, not ours — we just route.
//!   This matches the Anthropic compression path's
//!   `Outcome::Passthrough` behaviour.
//! - **Non-anthropic model**: skip compression, but still sign +
//!   forward. Other vendors (Amazon Titan, Cohere, AI21, Meta) have
//!   different body shapes that the proxy doesn't yet understand;
//!   we pass them through opaquely.
//! - **SigV4 signing failure**: log
//!   `event=bedrock_sigv4_failed`, return `500`. NEVER forwards
//!   unsigned.

use std::net::SocketAddr;
use std::time::{Instant, SystemTime};

use axum::body::Body;
use axum::extract::{ConnectInfo, Extension, Path, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures_util::StreamExt as _;
use http::HeaderName;
use url::Url;

use crate::bedrock::envelope::BedrockEnvelope;
use crate::bedrock::sigv4::{sign_request, SigningInputs};
use crate::bedrock::CompressionStats;
use crate::compression::{
    compress_anthropic_request, Outcome as AnthropicOutcome, PassthroughReason,
};
use crate::headers::filter_response_headers;
use crate::observability::{capture, ledger};
use crate::observability::{observe_bedrock_invoke_latency, record_bedrock_invoke};
use crate::proxy::AppState;
use crate::upstream_path::append_segments;
use crate::ProxyError;
// Phase F PR-F1 + PR-D3: the bedrock auth-mode layer
// (`classify_and_attach_auth_mode`) populates `request.extensions()`
// with `AuthMode` BEFORE this handler runs. We extract it via
// `Extension<AuthMode>` so the middleware-supplied value is the
// single source of truth — handler does NOT re-classify; that
// would risk drift from the middleware's resolution + WARN log.
use headroom_core::auth_mode::AuthMode;

use crate::bedrock::vendor::is_anthropic_model_id;

/// RAII guard that observes the `bedrock_invoke_latency_seconds`
/// histogram on drop. Created at handler entry; observed when the
/// guard goes out of scope no matter how the handler exits. Owning
/// `String` rather than `&str` for the labels avoids capture-order
/// dramas with the borrow checker on early-return paths.
struct LatencyGuard {
    model: String,
    region: String,
    start: Instant,
}

impl LatencyGuard {
    fn start(model: &str, region: &str) -> Self {
        Self {
            model: model.to_string(),
            region: region.to_string(),
            start: Instant::now(),
        }
    }
}

impl Drop for LatencyGuard {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed().as_secs_f64();
        observe_bedrock_invoke_latency(&self.model, &self.region, elapsed);
    }
}

/// AWS Bedrock Runtime DNS template. The `{}` placeholder is the
/// region. Only used when `Config::bedrock_endpoint` is `None`.
const BEDROCK_RUNTIME_HOST_TEMPLATE: &str = "bedrock-runtime.{region}.amazonaws.com";

/// Bedrock non-streaming action path segments. `invoke` is the legacy
/// InvokeModel surface; `converse` is the unified Converse surface.
/// Both mount the same handler (see `proxy.rs`), so the action is
/// resolved from the inbound path — otherwise `/converse` requests
/// would be forwarded to the upstream `/invoke` endpoint.
const INVOKE_ACTION: &str = "invoke";
const CONVERSE_ACTION: &str = "converse";

/// Resolve the Bedrock action from the inbound request path. Mirrors
/// `invoke_streaming::extract_streaming_action` for the non-streaming
/// surfaces (`/invoke`, `/converse`).
fn extract_invoke_action(path: &str) -> Option<&'static str> {
    if path.ends_with(&format!("/{INVOKE_ACTION}")) {
        Some(INVOKE_ACTION)
    } else if path.ends_with(&format!("/{CONVERSE_ACTION}")) {
        Some(CONVERSE_ACTION)
    } else {
        None
    }
}

/// Axum POST handler for `/model/{model_id}/invoke`.
///
/// Buffers the body so the live-zone compressor + SigV4 signer can
/// inspect it. Both are required to be applied to the SAME byte slice
/// — the signer hashes whatever the forwarder will actually send.
#[allow(clippy::too_many_arguments)] // axum extractors demand one argument per role
pub async fn handle_invoke(
    State(state): State<AppState>,
    ConnectInfo(client_addr): ConnectInfo<SocketAddr>,
    Extension(auth_mode): Extension<AuthMode>,
    Path(model_id): Path<String>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let _ = client_addr; // accepted for ConnectInfo extractor; not used directly today
    let request_id = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

    // PR-D3: latency stopwatch starts at handler entry (after
    // routing + middleware). The histogram observes wall-clock
    // time, so it captures upstream RTT + sign + compress as a
    // single number — operators can split contributions via the
    // `bedrock_*` structured-log timing fields if a slow path
    // shows up. Wrapped in a `LatencyGuard` so EVERY return path
    // (success, sign-failure, upstream-error, response-build error)
    // observes the histogram. RAII keeps the call site to one
    // line and rules out future regressions where someone adds a
    // new error path and forgets to instrument.
    let region = state.config.bedrock_region.clone();
    let _latency_guard = LatencyGuard::start(&model_id, &region);

    // PR-D3: count every invoke at handler entry (one per request,
    // before any error path can early-return). Pairs with the
    // structured log emitted below so operators can join the
    // counter with the trace by `request_id`.
    record_bedrock_invoke(&model_id, &region, auth_mode);

    tracing::info!(
        event = "bedrock_invoke_received",
        request_id = %request_id,
        method = %method,
        model_id = %model_id,
        region = %region,
        auth_mode = auth_mode.as_str(),
        body_bytes = body.len(),
        "bedrock invoke route received request"
    );

    // Savings ledger: constructed at handler ENTRY so every exit —
    // including proxy-side rejections (bad action path, missing
    // credentials, SigV4 failure) — produces exactly one record. A
    // credentials outage must show in /stats as a failure spike,
    // not as zero traffic. `forward_http` gives its 413 rejections
    // the same treatment.
    let mut pending_stats =
        capture::start_pending(&state, ledger::provider::BEDROCK, &model_id, &request_id);

    let is_anthropic = is_anthropic_model_id(&model_id);
    let (outbound_body, compression_stats): (Bytes, CompressionStats) = if is_anthropic {
        run_anthropic_compression(&body, &state, auth_mode, &request_id)
    } else {
        tracing::info!(
            event = "bedrock_compression_skipped",
            request_id = %request_id,
            model_id = %model_id,
            reason = "non_anthropic_vendor",
            "bedrock invoke: skipping live-zone compression for non-anthropic vendor"
        );
        (body.clone(), CompressionStats::default())
    };
    if let Some(p) = pending_stats.as_mut() {
        p.set_compression(
            compression_stats.tokens_before,
            compression_stats.tokens_after,
            compression_stats.transforms,
        );
    }

    // Resolve the Bedrock action from the inbound path so `/converse`
    // forwards to the upstream Converse endpoint instead of `/invoke`.
    // Both paths mount this handler (see `proxy.rs`); the streaming
    // sibling resolves its action the same way.
    let action = match extract_invoke_action(uri.path()) {
        Some(a) => a,
        None => {
            tracing::error!(
                event = "bedrock_invoke_action_invalid",
                request_id = %request_id,
                path = %uri.path(),
                "bedrock invoke: unrecognized action path"
            );
            capture::finalize_rejected(pending_stats.take());
            return error_response(
                StatusCode::BAD_REQUEST,
                "bedrock_invoke_action_invalid",
                "Unsupported Bedrock action path",
            );
        }
    };

    // Build the upstream URL based on configured endpoint or
    // region-derived default.
    let upstream_url = match build_bedrock_upstream(&state, &model_id, &uri, action) {
        Ok(u) => u,
        // The client sent a model id the proxy would have to rewrite
        // (dot segments, control characters): its fault, 400, and the
        // signer never sees the request.
        Err(ProxyError::InvalidPath(msg)) => {
            tracing::warn!(
                event = "bedrock_path_rejected",
                request_id = %request_id,
                model_id = %model_id,
                error = %msg,
                "bedrock invoke: refusing to forward a model id that would rewrite the upstream path"
            );
            return error_response(StatusCode::BAD_REQUEST, "bedrock_path_rejected", &msg);
        }
        Err(e) => {
            let msg = e.to_string();
            tracing::error!(
                event = "bedrock_endpoint_invalid",
                request_id = %request_id,
                error = %msg,
                "bedrock invoke: failed to construct upstream URL"
            );
            capture::finalize_rejected(pending_stats.take());
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "bedrock_endpoint_invalid",
                &msg,
            );
        }
    };

    // Resolve credentials. No silent fallback: missing creds → 5xx.
    let creds_source = match state.bedrock_credentials.as_ref() {
        Some(c) => c.clone(),
        None => {
            tracing::warn!(
                event = "bedrock_credentials_missing",
                request_id = %request_id,
                model_id = %model_id,
                "bedrock invoke: refusing to forward without AWS credentials"
            );
            capture::finalize_rejected(pending_stats.take());
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "bedrock_credentials_missing",
                "AWS credentials not configured; refusing to forward unsigned",
            );
        }
    };
    let creds = match creds_source.get().await {
        Ok(c) => c,
        Err(e) => {
            tracing::error!(
                event = "bedrock_credentials_refresh_failed",
                request_id = %request_id,
                model_id = %model_id,
                error = %e,
                "bedrock invoke: AWS credentials refresh failed; refusing to forward unsigned"
            );
            capture::finalize_rejected(pending_stats.take());
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "bedrock_credentials_refresh_failed",
                &e.to_string(),
            );
        }
    };

    // Build the headers we sign + forward. Start from the inbound
    // headers, drop the ones the upstream client manages, then sign.
    let extra_signed: Vec<(String, String)> = collect_signed_headers(&headers, &upstream_url);
    let extra_signed_refs: Vec<(&str, &str)> = extra_signed
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();

    let sign_inputs = SigningInputs {
        method: method.as_str(),
        url: &upstream_url,
        region: &state.config.bedrock_region,
        credentials: &creds,
        body: &outbound_body,
        extra_signed_headers: &extra_signed_refs,
        time: SystemTime::now(),
    };
    let signed = match sign_request(&sign_inputs) {
        Ok(s) => s,
        Err(e) => {
            tracing::error!(
                event = "bedrock_sigv4_failed",
                request_id = %request_id,
                model_id = %model_id,
                error = %e,
                "bedrock invoke: SigV4 signing failed; refusing to forward"
            );
            capture::finalize_rejected(pending_stats.take());
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "bedrock_sigv4_failed",
                &e.to_string(),
            );
        }
    };

    // Compose the outgoing header map. Start with the headers we'll
    // forward (filter out hop-by-hop / Host / Content-Length;
    // reqwest sets those itself), then layer the SigV4 outputs on
    // top — they replace any pre-existing copies of the same name.
    let mut outbound_headers = HeaderMap::new();
    for (name, value) in extra_signed.iter() {
        if let (Ok(n), Ok(v)) = (
            HeaderName::from_bytes(name.as_bytes()),
            http::HeaderValue::from_str(value),
        ) {
            outbound_headers.insert(n, v);
        }
    }
    for (name, value) in signed.entries.iter() {
        if let (Ok(n), Ok(v)) = (
            HeaderName::from_bytes(name.as_bytes()),
            http::HeaderValue::from_str(value),
        ) {
            outbound_headers.insert(n, v);
        }
    }

    // Forward. We surface upstream errors as 502; the byte path
    // streams the response back to the client.
    let reqwest_method = match reqwest::Method::from_bytes(method.as_str().as_bytes()) {
        Ok(m) => m,
        Err(e) => {
            tracing::error!(
                event = "bedrock_invalid_method",
                request_id = %request_id,
                error = %e,
                "bedrock invoke: invalid HTTP method"
            );
            capture::finalize_rejected(pending_stats.take());
            return error_response(
                StatusCode::BAD_REQUEST,
                "bedrock_invalid_method",
                &e.to_string(),
            );
        }
    };

    let upstream_resp = state
        .client
        .request(reqwest_method, upstream_url.clone())
        .headers(outbound_headers)
        .body(outbound_body.clone())
        .send()
        .await;

    let upstream_resp = match upstream_resp {
        Ok(r) => r,
        Err(e) => {
            if let Some(p) = pending_stats.take() {
                p.finalize_failed();
            }
            tracing::warn!(
                event = "bedrock_upstream_error",
                request_id = %request_id,
                error = %e,
                "bedrock invoke: upstream request failed"
            );
            let status = if e.is_timeout() {
                StatusCode::GATEWAY_TIMEOUT
            } else {
                StatusCode::BAD_GATEWAY
            };
            return error_response(status, "bedrock_upstream_error", &e.to_string());
        }
    };

    let status =
        StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    if !status.is_success() {
        if let Some(p) = pending_stats.as_mut() {
            p.mark_failed();
        }
    }
    let resp_headers = filter_response_headers(upstream_resp.headers());

    tracing::info!(
        event = "bedrock_invoke_forwarded",
        request_id = %request_id,
        model_id = %model_id,
        upstream_status = status.as_u16(),
        upstream_url = %upstream_url,
        "bedrock invoke: response forwarded"
    );

    // Stream the response body back without buffering. When the
    // savings ledger is recording, tee the bytes into a bounded
    // capture task that parses the sync response's usage block
    // (InvokeModel snake_case / Converse camelCase) at body end —
    // best-effort, never blocking the client byte path.
    let capture_tx = pending_stats
        .take()
        .map(|p| capture::spawn_json_usage_capture(capture::ResponseShape::Bedrock, p));
    let stream = upstream_resp.bytes_stream().map(move |r| match r {
        Ok(b) => {
            if let Some(tx) = &capture_tx {
                let _ = tx.try_send(b.clone());
            }
            Ok(b)
        }
        Err(e) => Err(std::io::Error::other(e)),
    });
    let body_out = Body::from_stream(stream);

    let mut builder = Response::builder().status(status);
    if let Some(h) = builder.headers_mut() {
        h.extend(resp_headers);
        if let Ok(v) = http::HeaderValue::from_str(&request_id) {
            h.insert(HeaderName::from_static("x-request-id"), v);
        }
    }
    builder.body(body_out).unwrap_or_else(|e| {
        tracing::error!(
            event = "bedrock_response_build_failed",
            request_id = %request_id,
            error = %e,
            "bedrock invoke: failed to build response"
        );
        Response::builder()
            .status(StatusCode::INTERNAL_SERVER_ERROR)
            .body(Body::from("internal handler error"))
            .expect("static response")
    })
}

/// Run the live-zone Anthropic compressor over a Bedrock-shape body.
///
/// The compressor only inspects `messages` — it doesn't care that the
/// Bedrock body has `anthropic_version` instead of `model`. The
/// `Outcome::Compressed` body bytes still preserve key order via
/// `serde_json`'s `preserve_order` feature, so the caller's
/// re-emission step (`ensure_anthropic_version_first`) almost always
/// no-ops. We still call it as a defence-in-depth assertion that
/// the byte order is correct before signing.
fn run_anthropic_compression(
    body: &Bytes,
    state: &AppState,
    _auth_mode: AuthMode,
    request_id: &str,
) -> (Bytes, CompressionStats) {
    // Detect envelope shape. A parseable InvokeModel envelope takes the
    // re-emit path below (anthropic_version pinned first); a non-envelope
    // body (e.g. a Converse-shaped payload) still runs through the
    // compressor but skips envelope re-emit. The body is NOT guaranteed
    // unchanged on parse failure — we log which path we took.
    let parsed_envelope = BedrockEnvelope::parse(body).is_ok();
    if parsed_envelope {
        tracing::info!(
            event = "bedrock_envelope_parsed",
            request_id = %request_id,
            body_bytes = body.len(),
            "bedrock invoke: envelope validated; dispatching to live-zone compressor"
        );
    } else {
        tracing::info!(
            event = "bedrock_envelope_parse_skipped",
            request_id = %request_id,
            "bedrock invoke: envelope parse skipped; attempting generic anthropic compression"
        );
    }

    // PR-E3: Bedrock uses IAM-signed AWS SigV4 downstream. Inbound
    // requests to the proxy may or may not carry their own auth, but
    // Bedrock itself is a subscription/IAM channel — never PAYG —
    // so we hard-code `RequestAuthMode::OAuth` to skip E3
    // cache_control auto-placement. This keeps the Bedrock byte
    // contract stable; live-zone compression continues to run.
    let outcome = compress_anthropic_request(
        body,
        state.config.compression_mode,
        state.config.cache_control_auto_frozen,
        headroom_core::auth_mode::AuthMode::OAuth,
        request_id,
    );
    match outcome {
        AnthropicOutcome::NoCompression => (body.clone(), CompressionStats::default()),
        AnthropicOutcome::Passthrough { reason } => {
            tracing::info!(
                event = "bedrock_compression_passthrough",
                request_id = %request_id,
                reason = ?reason,
                "bedrock invoke: live-zone dispatcher fell through to passthrough"
            );
            // The compressor's passthrough variants all leave bytes
            // unchanged. Forward the original.
            let _ = (PassthroughReason::ModeOff, PassthroughReason::NoMessages); // pin types
            (body.clone(), CompressionStats::default())
        }
        AnthropicOutcome::Compressed {
            body: new_body,
            tokens_before,
            tokens_after,
            strategies_applied,
            ..
        } => {
            let stats = CompressionStats {
                tokens_before: tokens_before as u64,
                tokens_after: tokens_after as u64,
                transforms: strategies_applied.iter().map(|s| s.to_string()).collect(),
            };
            if parsed_envelope {
                // Defence-in-depth: re-emit so anthropic_version is the
                // first key. With preserve_order this is a no-op on the
                // happy path.
                match BedrockEnvelope::ensure_anthropic_version_first(&new_body) {
                    Ok(b) => (b, stats),
                    Err(e) => {
                        tracing::error!(
                            event = "bedrock_envelope_reemit_failed",
                            request_id = %request_id,
                            error = %e,
                            "bedrock invoke: failed to re-emit envelope; falling back to original body"
                        );
                        // Original bytes forwarded ⇒ no compression
                        // happened as far as the wire is concerned.
                        (body.clone(), CompressionStats::default())
                    }
                }
            } else {
                (new_body, stats)
            }
        }
    }
}

/// Build the upstream URL for the Bedrock route. Honours the
/// operator-supplied `bedrock_endpoint` first (including any path prefix
/// on it), falling back to the region-derived default. The path is rebuilt
/// segment by segment — `/model/{model_id}/{action}` — from the decoded
/// route parameter, so a model id containing `/` (an inference-profile
/// ARN) is re-encoded as one `%2F` segment, and a model id that would
/// change the path's shape (`..`, empty, control characters) is rejected
/// with `ProxyError::InvalidPath` (400). See `crate::upstream_path`.
fn build_bedrock_upstream(
    state: &AppState,
    model_id: &str,
    uri: &Uri,
    action: &str,
) -> Result<Url, ProxyError> {
    let base = match state.config.bedrock_endpoint.as_ref() {
        Some(u) => u.clone(),
        None => {
            let host =
                BEDROCK_RUNTIME_HOST_TEMPLATE.replace("{region}", &state.config.bedrock_region);
            Url::parse(&format!("https://{host}/")).map_err(|e| {
                ProxyError::InvalidUpstream(format!("bedrock derived base URL parse error: {e}"))
            })?
        }
    };
    let mut joined = append_segments(&base, ["model", model_id, action])?;
    if let Some(q) = uri.query() {
        joined.set_query(Some(q));
    }
    Ok(joined)
}

/// Build the list of headers to sign + forward. Drops hop-by-hop,
/// `host`, `content-length` (reqwest manages those), `authorization`
/// (we replace it with the SigV4 output). Lower-cases names for
/// canonical-request consistency.
fn collect_signed_headers(headers: &HeaderMap, upstream_url: &Url) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::with_capacity(headers.len() + 1);
    for (name, value) in headers.iter() {
        let n = name.as_str().to_ascii_lowercase();
        if matches!(
            n.as_str(),
            "host"
                | "content-length"
                | "connection"
                | "keep-alive"
                | "proxy-authenticate"
                | "proxy-authorization"
                | "te"
                | "trailers"
                | "transfer-encoding"
                | "upgrade"
                | "authorization"
                | "x-amz-date"
                | "x-amz-content-sha256"
        ) {
            // Drop client-managed + signer-managed headers.
            continue;
        }
        if n.starts_with("x-headroom-") {
            // Internal headers are stripped from upstream traffic
            // (PR-A5). The Bedrock route inherits the same default.
            continue;
        }
        if let Ok(v) = value.to_str() {
            out.push((n, v.to_string()));
        }
    }
    // Signer requires `host` in the canonical request. Add it
    // explicitly from the upstream URL — the inbound `host` header
    // (the proxy's listening hostname) is wrong for the canonical
    // request.
    if let Some(host) = upstream_url.host_str() {
        let host_value = match upstream_url.port() {
            Some(p) => format!("{host}:{p}"),
            None => host.to_string(),
        };
        out.push(("host".to_string(), host_value));
    }
    out
}

fn error_response(status: StatusCode, event: &str, msg: &str) -> Response {
    let body = serde_json::json!({
        "error": {
            "type": event,
            "message": msg,
        }
    })
    .to_string();
    let _ = event;
    let mut resp = Response::builder()
        .status(status)
        .body(Body::from(body))
        .expect("static error response");
    resp.headers_mut().insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    resp.into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Vendor/model-id classification is tested in `bedrock::vendor`.

    #[test]
    fn extract_invoke_action_supports_both_bedrock_paths() {
        assert_eq!(
            extract_invoke_action("/model/anthropic.claude-3-haiku-20240307-v1:0/invoke"),
            Some(INVOKE_ACTION)
        );
        assert_eq!(
            extract_invoke_action("/model/anthropic.claude-3-haiku-20240307-v1:0/converse"),
            Some(CONVERSE_ACTION)
        );
        // Streaming actions are handled by `invoke_streaming`, not here.
        assert_eq!(
            extract_invoke_action(
                "/model/anthropic.claude-3-haiku-20240307-v1:0/invoke-with-response-stream"
            ),
            None
        );
        assert_eq!(extract_invoke_action("/model/foo/unknown"), None);
    }

    #[test]
    fn build_upstream_routes_converse_to_converse_endpoint() {
        use crate::config::Config;
        let mut config = Config::for_test(Url::parse("http://up:8080").unwrap());
        config.bedrock_region = "us-west-2".to_string();
        let state = AppState {
            config: std::sync::Arc::new(config),
            client: reqwest::Client::new(),
            relay_client: reqwest::Client::new(),
            bedrock_credentials: None,
            drift_state: crate::cache_stabilization::drift_detector::DriftState::new(8),
            beta_sticky: crate::cache_stabilization::beta_sticky::BetaStickyState::new(8),
            vertex_token_source: std::sync::Arc::new(crate::vertex::StaticTokenSource::new(
                "test".to_string(),
            )),
            stats: std::sync::Arc::new(ledger::Ledger::in_memory()),
        };
        let uri: Uri = "/model/anthropic.claude-3-haiku-20240307-v1:0/converse"
            .parse()
            .unwrap();
        let action = extract_invoke_action(uri.path()).unwrap();
        let url = build_bedrock_upstream(
            &state,
            "anthropic.claude-3-haiku-20240307-v1:0",
            &uri,
            action,
        )
        .unwrap();
        assert_eq!(
            url.as_str(),
            "https://bedrock-runtime.us-west-2.amazonaws.com/model/anthropic.claude-3-haiku-20240307-v1:0/converse"
        );
    }

    #[test]
    fn build_upstream_uses_region_default() {
        use crate::config::Config;
        let mut config = Config::for_test(Url::parse("http://up:8080").unwrap());
        config.bedrock_region = "us-west-2".to_string();
        let state = AppState {
            config: std::sync::Arc::new(config),
            client: reqwest::Client::new(),
            relay_client: reqwest::Client::new(),
            bedrock_credentials: None,
            // PR-E6: small capacity is fine — the Bedrock URL builder
            // unit test never observes drift, but `AppState` requires
            // the field to be populated.
            drift_state: crate::cache_stabilization::drift_detector::DriftState::new(8),
            beta_sticky: crate::cache_stabilization::beta_sticky::BetaStickyState::new(8),
            // PR-D4: unit tests for the Bedrock URL builder don't
            // touch the Vertex route, but `AppState` is one struct
            // — supply a dummy token source so the test compiles.
            vertex_token_source: std::sync::Arc::new(crate::vertex::StaticTokenSource::new(
                "test".to_string(),
            )),
            stats: std::sync::Arc::new(ledger::Ledger::in_memory()),
        };
        let uri: Uri = "/model/anthropic.claude-3-haiku-20240307-v1:0/invoke"
            .parse()
            .unwrap();
        let url = build_bedrock_upstream(
            &state,
            "anthropic.claude-3-haiku-20240307-v1:0",
            &uri,
            "invoke",
        )
        .unwrap();
        assert_eq!(
            url.as_str(),
            "https://bedrock-runtime.us-west-2.amazonaws.com/model/anthropic.claude-3-haiku-20240307-v1:0/invoke"
        );
    }

    #[test]
    fn build_upstream_honors_explicit_endpoint() {
        use crate::config::Config;
        let mut config = Config::for_test(Url::parse("http://up:8080").unwrap());
        config.bedrock_endpoint = Some(Url::parse("http://127.0.0.1:9999").unwrap());
        let state = AppState {
            config: std::sync::Arc::new(config),
            client: reqwest::Client::new(),
            relay_client: reqwest::Client::new(),
            bedrock_credentials: None,
            // PR-E6: see above — drift detector is unused by this
            // test; we just satisfy the struct shape.
            drift_state: crate::cache_stabilization::drift_detector::DriftState::new(8),
            beta_sticky: crate::cache_stabilization::beta_sticky::BetaStickyState::new(8),
            // PR-D4: unit tests for the Bedrock URL builder don't
            // touch the Vertex route, but `AppState` is one struct
            // — supply a dummy token source so the test compiles.
            vertex_token_source: std::sync::Arc::new(crate::vertex::StaticTokenSource::new(
                "test".to_string(),
            )),
            stats: std::sync::Arc::new(ledger::Ledger::in_memory()),
        };
        let uri: Uri = "/model/anthropic.claude-3-haiku-20240307-v1:0/invoke"
            .parse()
            .unwrap();
        let url = build_bedrock_upstream(
            &state,
            "anthropic.claude-3-haiku-20240307-v1:0",
            &uri,
            "invoke",
        )
        .unwrap();
        assert_eq!(
            url.as_str(),
            "http://127.0.0.1:9999/model/anthropic.claude-3-haiku-20240307-v1:0/invoke"
        );
    }

    #[test]
    fn collect_signed_headers_strips_client_managed() {
        let mut headers = HeaderMap::new();
        headers.insert("content-type", "application/json".parse().unwrap());
        headers.insert("host", "proxy.example".parse().unwrap());
        headers.insert("authorization", "Bearer x".parse().unwrap());
        headers.insert("x-headroom-mode", "live".parse().unwrap());
        headers.insert("accept", "application/json".parse().unwrap());
        let upstream =
            Url::parse("https://bedrock-runtime.us-east-1.amazonaws.com/model/x/invoke").unwrap();
        let out = collect_signed_headers(&headers, &upstream);
        let names: Vec<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
        assert!(names.contains(&"content-type"));
        assert!(names.contains(&"accept"));
        assert!(names.contains(&"host"));
        assert!(!names.contains(&"authorization"));
        assert!(!names.contains(&"x-headroom-mode"));
        // host must be the upstream host, not the proxy host.
        let host = out
            .iter()
            .find(|(k, _)| k == "host")
            .map(|(_, v)| v.as_str())
            .unwrap();
        assert_eq!(host, "bedrock-runtime.us-east-1.amazonaws.com");
    }
}
