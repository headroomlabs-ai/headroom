//! Configuration for the proxy: CLI flags + env vars.

use crate::browser_origin::TrustedBrowserOrigins;
use crate::headers::TrustedGatewayCidrs;
use crate::inbound_auth::ProxyToken;
use clap::{Parser, ValueEnum};
use headroom_core::rollout::{
    feature_names, split_feature_names, Feature, RolloutChannel, RolloutSnapshot,
};
use std::net::SocketAddr;
use std::time::Duration;
use url::Url;

/// Compression mode policy for the `/v1/messages` endpoint.
///
/// Drives whether `compress_anthropic_request` does any work. `off` is
/// byte-faithful passthrough; `live_zone` routes the request through
/// the headroom-core live-zone dispatcher, which compresses only the
/// live-zone blocks (latest user message, latest tool/function/shell/
/// patch outputs) via the per-content-type compressor table.
///
/// We do NOT add an `icm` mode (the deleted code path) or a
/// `passthrough` alias for `off` — those names are misleading. The
/// only legal values are `off` (compression disabled) and `live_zone`
/// (compress only the live-zone blocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "snake_case")]
pub enum CompressionMode {
    /// Compression disabled. Body forwards byte-equal to upstream.
    /// This is the default.
    Off,
    /// Compress only live-zone blocks (latest user message,
    /// latest tool/function/shell/patch outputs) via the
    /// headroom-core live-zone dispatcher's per-content-type
    /// compressors.
    LiveZone,
}

/// Policy for stripping internal `x-headroom-*` headers from upstream-bound
/// requests (PR-A5, fixes P5-49).
///
/// When `enabled` (default), every header whose name starts with
/// `x-headroom-` is dropped before the upstream call. Stops fingerprinting
/// of the proxy via subscription-revocation flags (`x-headroom-bypass`,
/// `x-headroom-mode`, etc.) and prevents leakage of internal user-id /
/// stack / base-url headers.
///
/// When `disabled`, internal headers are forwarded verbatim. This is an
/// explicit operator opt-in for diagnostic shadow tracing — NOT a fallback.
/// Document the trade-off in `docs/configuration.md` before flipping this.
///
/// Source priority: CLI flag → `HEADROOM_PROXY_STRIP_INTERNAL_HEADERS`
/// env var → default (`enabled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "snake_case")]
pub enum StripInternalHeaders {
    /// Strip every `x-headroom-*` header from upstream-bound requests.
    /// Default. Operationally safe.
    Enabled,
    /// Forward `x-headroom-*` to upstream verbatim. Diagnostic-only;
    /// exposes internal flags to the upstream and reveals the proxy.
    Disabled,
}

impl StripInternalHeaders {
    /// Stable snake_case name suitable for log fields.
    pub fn as_str(self) -> &'static str {
        match self {
            StripInternalHeaders::Enabled => "enabled",
            StripInternalHeaders::Disabled => "disabled",
        }
    }

    /// Convenience: is the strip switched on?
    pub fn is_enabled(self) -> bool {
        matches!(self, StripInternalHeaders::Enabled)
    }
}

/// Policy for automatically deriving `frozen_message_count` from the
/// customer's `cache_control` markers (PR-A4).
///
/// When `enabled` (default), the live-zone dispatcher will walk
/// `messages[*].content[*].cache_control` and bump the floor below
/// which compression is forbidden. When `disabled`, the floor stays
/// at 0 regardless of markers — Phase B's dispatcher will then treat
/// every message as live-zone, which is dangerous in production but
/// useful for benchmarking the cache-control machinery.
///
/// `system` and `tools[*]` markers never bump `frozen_count` because
/// those fields are *always* part of the cache hot zone (invariant I2);
/// they're guaranteed-immutable independently of marker placement.
///
/// Source priority: CLI flag → `HEADROOM_PROXY_CACHE_CONTROL_AUTO_FROZEN`
/// env var → default (`enabled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "snake_case")]
pub enum CacheControlAutoFrozen {
    /// Walk customer `cache_control` markers and derive
    /// `frozen_message_count` automatically. Default.
    Enabled,
    /// Ignore customer `cache_control` markers when deriving
    /// `frozen_message_count`; the function returns 0 regardless of
    /// what the body contains. Intended for benchmarking and the
    /// "no automatic floor" testing path; not for production use.
    Disabled,
}

impl CacheControlAutoFrozen {
    /// Stable snake_case name suitable for log fields. Mirrors
    /// `CompressionMode::as_str` so the two policy fields render
    /// identically in JSON tracing output.
    pub fn as_str(self) -> &'static str {
        match self {
            CacheControlAutoFrozen::Enabled => "enabled",
            CacheControlAutoFrozen::Disabled => "disabled",
        }
    }

    /// Convenience: is the auto-frozen derivation switched on? Most
    /// callers want the boolean rather than pattern-matching on the
    /// enum.
    pub fn is_enabled(self) -> bool {
        matches!(self, CacheControlAutoFrozen::Enabled)
    }
}

/// Phase F PR-F2.1: feature flag for the per-auth-mode
/// `CompressionPolicy` enforcement.
///
/// `enabled` (default, from c5/5 onward): the policy struct's
/// per-mode values take effect. For Subscription specifically, the
/// cache aligner is skipped and the dispatcher gates on
/// `policy.live_zone_compression_enabled()` (a no-op in F2.1 since
/// that helper currently always returns `true`, but kept as a hook
/// so F2.2 can flip without touching call sites).
///
/// `disabled`: the proxy still classifies `auth_mode` and derives a
/// `CompressionPolicy` for telemetry, but every dispatcher and
/// transform behaves as if the mode were `Payg` — bit-for-bit the
/// pre-F2.1 behaviour. Operators can flip back to this for rollback
/// if F2.1 surfaces a subscription regression — instant if config is
/// hot-reloaded, redeploy otherwise.
///
/// Source priority: CLI flag →
/// `HEADROOM_PROXY_AUTH_MODE_POLICY_ENFORCEMENT` env var →
/// default (`enabled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "snake_case")]
pub enum AuthModePolicyEnforcement {
    /// Per-mode policy IS enforced. Subscription users see no
    /// cache_aligner; the dispatcher reads
    /// `policy.live_zone_compression_enabled()`. Default.
    Enabled,
    /// Per-mode policy IS NOT enforced. Every mode runs the PAYG
    /// pipeline, identical to pre-F2.1 behaviour. Rollback opt-out.
    Disabled,
}

impl AuthModePolicyEnforcement {
    pub fn as_str(self) -> &'static str {
        match self {
            AuthModePolicyEnforcement::Enabled => "enabled",
            AuthModePolicyEnforcement::Disabled => "disabled",
        }
    }

    pub fn is_enabled(self) -> bool {
        matches!(self, AuthModePolicyEnforcement::Enabled)
    }
}

impl CompressionMode {
    /// Stable snake_case name suitable for log fields. Avoids relying
    /// on `Debug` (which renders `Off`/`LiveZone`) or `Display`
    /// (which we don't implement to keep `ValueEnum` the single
    /// source of truth for stringification).
    pub fn as_str(self) -> &'static str {
        match self {
            CompressionMode::Off => "off",
            CompressionMode::LiveZone => "live_zone",
        }
    }
}

/// Session-sticky provider beta headers (parity port of the Python
/// proxy's `HEADROOM_BETA_HEADER_STICKY`; see
/// `cache_stabilization::beta_sticky`).
///
/// When `enabled` (default), the proxy unions each request's
/// `anthropic-beta` / `openai-beta` tokens with the tokens previously
/// seen for the same conversation and forwards the union, so a client
/// dropping a beta token mid-conversation doesn't rotate the upstream
/// prefix-cache key.
///
/// When `disabled`, the client header is forwarded verbatim and no
/// per-session token state is kept. Diagnostic operator opt-in — NOT
/// a fallback per realignment build constraint #4.
///
/// Source priority: CLI flag → `HEADROOM_PROXY_BETA_HEADER_STICKY`
/// env var → default (`enabled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "snake_case")]
pub enum BetaHeaderSticky {
    /// Union beta tokens per conversation and forward the union.
    /// Default. Matches the Python proxy's default behaviour.
    Enabled,
    /// Forward the client's beta header verbatim; keep no state.
    /// Diagnostic-only.
    Disabled,
}

impl BetaHeaderSticky {
    /// Stable snake_case name suitable for log fields.
    pub fn as_str(self) -> &'static str {
        match self {
            BetaHeaderSticky::Enabled => "enabled",
            BetaHeaderSticky::Disabled => "disabled",
        }
    }

    /// Convenience: is the sticky union switched on?
    pub fn is_enabled(self) -> bool {
        matches!(self, BetaHeaderSticky::Enabled)
    }
}

#[derive(Debug, Clone, Parser)]
#[command(
    name = "headroom-proxy",
    version,
    about = "Headroom transparent reverse proxy"
)]
pub struct CliArgs {
    /// Runtime rollout channel that bounds which managed features may run.
    ///
    /// `stable` admits only features that have completed bake time. `beta` and
    /// `canary` admit progressively newer features. `dev` is for local work.
    /// Explicit feature requests still cannot cross this boundary unless the
    /// unsafe override is set.
    #[arg(
        long = "rollout-channel",
        env = "HEADROOM_ROLLOUT_CHANNEL",
        default_value = "stable",
        value_parser = parse_rollout_channel,
    )]
    pub rollout_channel: String,

    /// Comma-separated rollout features to request explicitly.
    #[arg(
        long = "features",
        env = "HEADROOM_FEATURES",
        default_value = "",
        value_parser = parse_rollout_features,
    )]
    pub features: String,

    /// Comma-separated rollout features to force off. Disable wins over defaults
    /// and explicit enable requests.
    #[arg(
        long = "disable-features",
        env = "HEADROOM_DISABLE_FEATURES",
        default_value = "",
        value_parser = parse_rollout_features,
    )]
    pub disable_features: String,

    /// Break-glass override that allows unstable features below their channel.
    /// Intended only for emergency mitigation and should be visible in logs.
    #[arg(
        long = "unsafe-allow-unstable-features",
        env = "HEADROOM_UNSAFE_ALLOW_UNSTABLE_FEATURES",
        default_value_t = false,
        action = clap::ArgAction::Set,
    )]
    pub unsafe_allow_unstable_features: bool,

    /// Address the proxy listens on. Loopback by default, like the Python
    /// proxy; a non-loopback address needs `HEADROOM_PROXY_TOKEN` (or
    /// `HEADROOM_ALLOW_UNAUTHENTICATED_BIND=1`) to start.
    #[arg(long, env = "HEADROOM_PROXY_LISTEN", default_value = "127.0.0.1:8787")]
    pub listen: SocketAddr,

    /// Restrict the Prometheus `/metrics` scrape endpoint to loopback
    /// clients. Default `false` to preserve existing behaviour (the
    /// endpoint is reachable from wherever the proxy is bound). Set to
    /// `true` — recommended whenever `--listen` binds a non-loopback
    /// address — so `/metrics` (token counts, per-session cache-hit
    /// rates, rate-limit gauges) is served only to `127.0.0.1` / `::1`
    /// and returns 403 otherwise. This is defense-in-depth alongside
    /// firewalling the path.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_METRICS_REQUIRE_LOOPBACK`
    /// env var → default (`false`).
    #[arg(
        long = "metrics-require-loopback",
        env = "HEADROOM_PROXY_METRICS_REQUIRE_LOOPBACK",
        default_value_t = false,
        action = clap::ArgAction::Set,
    )]
    pub metrics_require_loopback: bool,

    /// Inbound proxy token. When set, every request from a non-loopback
    /// peer must present it as `x-headroom-proxy-token` or
    /// `Authorization: Bearer`, the same rules as the Python proxy, or it
    /// gets 401 without reaching the upstream. Prefer the env var: a
    /// command-line value is visible in the process list. A non-loopback
    /// `--listen` refuses to start without it unless
    /// `HEADROOM_ALLOW_UNAUTHENTICATED_BIND=1` acknowledges the open bind.
    #[arg(
        long = "proxy-token",
        env = "HEADROOM_PROXY_TOKEN",
        hide_env_values = true
    )]
    pub proxy_token: Option<String>,

    /// Upstream base URL the proxy forwards to (e.g. http://127.0.0.1:8788).
    /// REQUIRED — there is no default; we want operators to be explicit.
    #[arg(long, env = "HEADROOM_PROXY_UPSTREAM")]
    pub upstream: Url,

    /// End-to-end timeout for a single upstream request (long, since LLM
    /// streams may run for many minutes).
    #[arg(long, default_value = "600s", value_parser = parse_duration)]
    pub upstream_timeout: Duration,

    /// TCP/TLS connect timeout for upstream.
    #[arg(long, default_value = "10s", value_parser = parse_duration)]
    pub upstream_connect_timeout: Duration,

    /// Max body size for buffered cases (does NOT bound streaming bodies).
    #[arg(long, default_value = "100MB", value_parser = parse_bytes)]
    pub max_body_bytes: u64,

    /// Log level / filter (RUST_LOG-style). Default: info.
    #[arg(long, default_value = "info")]
    pub log_level: String,

    /// Peer networks whose `X-Forwarded-Proto` is honored as the
    /// browser-facing scheme (comma-separated IPv4/IPv6 CIDRs). Loopback
    /// peers are always honored. Empty (default) trusts only loopback, so
    /// an off-host TLS gateway needs its address here. Same env var and
    /// parsing as the Python proxy.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS`
    /// env var → empty.
    #[arg(
        long = "trusted-gateway-cidrs",
        env = "HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS",
        default_value = ""
    )]
    pub trusted_gateway_cidrs: TrustedGatewayCidrs,

    /// Comma-separated origins by which browsers reach this proxy under a
    /// hostname (an IP-literal `Host` needs no entry). Same env var as the
    /// Python proxy; `*` lists nothing here.
    #[arg(long = "ws-origins", env = "HEADROOM_WS_ORIGINS", default_value = "")]
    pub ws_origins: String,

    /// As `--ws-origins`; an origin in either list counts.
    #[arg(
        long = "cors-origins",
        env = "HEADROOM_CORS_ORIGINS",
        default_value = ""
    )]
    pub cors_origins: String,

    /// The upstream is the Headroom Python proxy on this machine. Non-local
    /// callers are then relayed under `Host: headroom-remote.invalid` even
    /// with `--no-rewrite-host`, and callers that presented the proxy token
    /// carry `X-Headroom-Front-Proof` (only to a loopback upstream). Leave it
    /// off for any other upstream: a generic backend then keeps the caller's
    /// public `Host` under `--no-rewrite-host` and never sees the proof.
    #[arg(
        long = "python-upstream",
        env = "HEADROOM_PROXY_PYTHON_UPSTREAM",
        default_value_t = false,
        action = clap::ArgAction::Set,
    )]
    pub python_upstream: bool,

    /// Rewrite the outgoing Host header to the upstream host (default).
    /// Pair with --no-rewrite-host to preserve the client-supplied Host.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub rewrite_host: bool,

    /// Convenience flag matching the spec; sets rewrite_host=false when present.
    #[arg(long = "no-rewrite-host", default_value_t = false)]
    pub no_rewrite_host: bool,

    /// Maximum time to wait for in-flight requests to finish on shutdown.
    #[arg(long, default_value = "30s", value_parser = parse_duration)]
    pub graceful_shutdown_timeout: Duration,

    /// Enable Headroom compression on LLM-shaped requests
    /// (currently: `POST /v1/messages` for Anthropic). When off,
    /// the proxy stays a pure streaming passthrough.
    ///
    /// Off by default so existing operators get unchanged behaviour
    /// and the integration-test harness doesn't need to opt out
    /// per-test. Operators wanting to demo the compressor pass
    /// `--compression` (or set `HEADROOM_PROXY_COMPRESSION=1`).
    #[arg(
        long = "compression",
        env = "HEADROOM_PROXY_COMPRESSION",
        default_value_t = false
    )]
    pub compression: bool,

    /// Maximum body size to buffer for compression. Bodies larger
    /// than this get forwarded unchanged. Defaults to `--max-body-bytes`
    /// when unset, so operators only need to tune one knob unless
    /// they have a specific reason to cap compression separately.
    #[arg(long, value_parser = parse_bytes)]
    pub compression_max_body_bytes: Option<u64>,

    /// Compression mode policy for `/v1/messages`.
    ///
    /// `off` (default): byte-faithful passthrough on every request.
    /// `live_zone`: routes the request through the headroom-core
    /// live-zone dispatcher, which compresses eligible live-zone
    /// blocks via its per-content-type compressor table.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_COMPRESSION_MODE`
    /// env var → default (`off`).
    #[arg(
        long = "compression-mode",
        env = "HEADROOM_PROXY_COMPRESSION_MODE",
        value_enum,
        default_value_t = CompressionMode::Off,
    )]
    pub compression_mode: CompressionMode,

    /// Whether to derive `frozen_message_count` from customer
    /// `cache_control` markers in the request body (PR-A4).
    ///
    /// `enabled` (default): walk `messages[*].content[*].cache_control`
    /// and bump the floor for live-zone compression so any message
    /// the customer cache-pinned is left untouched. `disabled`: skip
    /// the walk; the floor stays at 0. The off switch exists for
    /// benchmark setups that want to measure compression independent
    /// of marker placement; it is NOT recommended for production.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_CACHE_CONTROL_AUTO_FROZEN`
    /// env var → default (`enabled`).
    #[arg(
        long = "cache-control-auto-frozen",
        env = "HEADROOM_PROXY_CACHE_CONTROL_AUTO_FROZEN",
        value_enum,
        default_value_t = CacheControlAutoFrozen::Enabled,
    )]
    pub cache_control_auto_frozen: CacheControlAutoFrozen,

    /// Phase F PR-F2.1 c5/5: per-auth-mode `CompressionPolicy`
    /// enforcement is now ON by default. Subscription users skip
    /// CacheAligner; PAYG/OAuth keep current behaviour. Operators
    /// can flip back to `disabled` via the env var if F2.1 surfaces
    /// any subscription regression.
    ///
    /// Source priority: CLI flag →
    /// `HEADROOM_PROXY_AUTH_MODE_POLICY_ENFORCEMENT` env var →
    /// default (`enabled` from c5/5 onward).
    #[arg(
        long = "auth-mode-policy-enforcement",
        env = "HEADROOM_PROXY_AUTH_MODE_POLICY_ENFORCEMENT",
        value_enum,
        default_value_t = AuthModePolicyEnforcement::Enabled,
    )]
    pub auth_mode_policy_enforcement: AuthModePolicyEnforcement,

    /// Strip internal `x-headroom-*` headers from upstream-bound
    /// requests (PR-A5, fixes P5-49). Default `enabled`. The `disabled`
    /// path is operator opt-in for diagnostic shadow tracing only —
    /// NOT a fallback per realignment build constraint #4.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_STRIP_INTERNAL_HEADERS`
    /// env var → default (`enabled`).
    #[arg(
        long = "strip-internal-headers",
        env = "HEADROOM_PROXY_STRIP_INTERNAL_HEADERS",
        value_enum,
        default_value_t = StripInternalHeaders::Enabled,
    )]
    pub strip_internal_headers: StripInternalHeaders,

    /// Session-sticky provider beta headers: union `anthropic-beta` /
    /// `openai-beta` tokens per conversation so a client dropping a
    /// token mid-conversation doesn't bust the upstream prefix cache.
    /// Parity port of the Python proxy's `SessionBetaTracker` (PR-A6).
    /// Default `enabled`; `disabled` is a diagnostic operator opt-in.
    ///
    /// Active only when the compression interceptor is on
    /// (`--compression` / `HEADROOM_PROXY_COMPRESSION=1`): with the
    /// interceptor off the proxy is a strict byte-pipe and never
    /// mutates headers. Startup logs a warning when this is `enabled`
    /// while `--compression` is off.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_BETA_HEADER_STICKY`
    /// env var → default (`enabled`).
    #[arg(
        long = "beta-header-sticky",
        env = "HEADROOM_PROXY_BETA_HEADER_STICKY",
        value_enum,
        default_value_t = BetaHeaderSticky::Enabled,
    )]
    pub beta_header_sticky: BetaHeaderSticky,

    /// Phase C PR-C4: enable the `/v1/responses` SSE streaming
    /// pipeline. When `true` (default), `Accept: text/event-stream`
    /// requests on `/v1/responses` flow through the byte-level SSE
    /// framer + Responses state-machine telemetry tee that PR-C1
    /// wired into `forward_http`'s response stream. When `false`,
    /// the streaming pipeline is bypassed and the SSE response is
    /// proxied as opaque bytes (no framer, no state machine,
    /// strictly fewer logs). Bypass exists ONLY for emergency
    /// rollback of the streaming pipeline without flipping the
    /// global `--compression` switch — it is NOT a fallback path.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_ENABLE_RESPONSES_STREAMING`
    /// env var → default (`true`).
    #[arg(
        long = "enable-responses-streaming",
        env = "HEADROOM_PROXY_ENABLE_RESPONSES_STREAMING",
        default_value_t = true,
        action = clap::ArgAction::Set,
    )]
    pub enable_responses_streaming: bool,

    /// Phase C PR-C4: enable the `/v1/conversations*` passthrough
    /// surface. When `true` (default), the proxy mounts explicit
    /// axum routes for OpenAI's Conversations API
    /// (`POST/GET/DELETE /v1/conversations/...` and the nested
    /// `/items` paths) and forwards every request upstream
    /// byte-equal with structured-log instrumentation
    /// (`event = "conversations_passthrough_pr_c4"`). When `false`,
    /// requests still reach upstream via the catch-all but lose
    /// the per-route logging. Compression on conversation items
    /// is NOT performed in this PR — `enable_conversations_passthrough`
    /// is strictly an instrumentation switch.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_ENABLE_CONVERSATIONS_PASSTHROUGH`
    /// env var → default (`true`).
    #[arg(
        long = "enable-conversations-passthrough",
        env = "HEADROOM_PROXY_ENABLE_CONVERSATIONS_PASSTHROUGH",
        default_value_t = true,
        action = clap::ArgAction::Set,
    )]
    pub enable_conversations_passthrough: bool,

    /// Phase D PR-D1: enable the native Bedrock InvokeModel route.
    /// When `true`, `POST /model/{model_id}/invoke` is
    /// handled by the Rust `bedrock::invoke` handler — Anthropic-shape
    /// bodies run through the live-zone compression path and the
    /// proxy re-signs the request with SigV4 before forwarding to
    /// the configured Bedrock endpoint. When `false`, the routes are
    /// not mounted and requests fall through to the catch-all
    /// (which forwards to `--upstream` byte-equal but does NOT
    /// re-sign — operators MUST run an unsigned upstream that
    /// happens to know what to do, otherwise this fails closed).
    ///
    /// Default `false`: the route signs every request it receives with
    /// this host's AWS credentials and does not authenticate the caller,
    /// so only enable it where every caller that can reach `--listen`
    /// may use those credentials. `--features native_bedrock` also
    /// enables it; `false` here (or `--disable-features native_bedrock`)
    /// forces it off.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_ENABLE_BEDROCK_NATIVE`
    /// env var → rollout (`native_bedrock`, not on by default).
    #[arg(
        long = "enable-bedrock-native",
        env = "HEADROOM_PROXY_ENABLE_BEDROCK_NATIVE",
        action = clap::ArgAction::Set,
    )]
    pub enable_bedrock_native: Option<bool>,

    /// AWS region to use when signing Bedrock requests. Default
    /// `us-east-1`. The Bedrock endpoint URL derived from this
    /// region is `https://bedrock-runtime.{region}.amazonaws.com`
    /// (override via `--bedrock-endpoint` for FIPS or VPC endpoints).
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_BEDROCK_REGION`
    /// env var → `AWS_REGION` env var → default (`us-east-1`).
    #[arg(
        long = "bedrock-region",
        env = "HEADROOM_PROXY_BEDROCK_REGION",
        default_value = "us-east-1"
    )]
    pub bedrock_region: String,

    /// Bedrock endpoint base URL. When unset (the common case), the
    /// proxy derives `https://bedrock-runtime.{bedrock_region}.amazonaws.com`
    /// from the configured region. Override for FIPS endpoints
    /// (`bedrock-runtime-fips.{region}.amazonaws.com`), VPC endpoints,
    /// or local-mock test setups.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_BEDROCK_ENDPOINT`
    /// env var → derived-from-region.
    #[arg(long = "bedrock-endpoint", env = "HEADROOM_PROXY_BEDROCK_ENDPOINT")]
    pub bedrock_endpoint: Option<Url>,

    /// AWS profile name passed to the `aws-config` default credential
    /// chain. When unset, the chain uses the default behaviour
    /// (env vars → `[default]` profile → IMDS / ECS task role).
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_AWS_PROFILE`
    /// env var → `AWS_PROFILE` env var → default chain.
    #[arg(long = "aws-profile", env = "HEADROOM_PROXY_AWS_PROFILE")]
    pub aws_profile: Option<String>,

    /// Phase D PR-D2: validate the prelude + message CRC32 on each
    /// inbound Bedrock EventStream frame. Default `true` — production
    /// MUST validate. Operators flip to `false` ONLY for debugging a
    /// suspected wire-format issue (e.g. a corrupt-but-cooperative
    /// upstream that emits invalid CRCs intentionally). When disabled,
    /// the proxy still parses message boundaries; it just doesn't
    /// reject on CRC mismatch. Per project policy, every flag flip
    /// is logged at app-build time.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_BEDROCK_VALIDATE_EVENTSTREAM_CRC`
    /// env var → default (`true`).
    #[arg(
        long = "bedrock-validate-eventstream-crc",
        env = "HEADROOM_PROXY_BEDROCK_VALIDATE_EVENTSTREAM_CRC",
        default_value_t = true,
        action = clap::ArgAction::Set,
    )]
    pub bedrock_validate_eventstream_crc: bool,

    /// Phase D PR-D4: GCP Vertex region for the publisher path
    /// (`{region}-aiplatform.googleapis.com`). Default `us-central1`
    /// (matches the GCP-published default region for Anthropic
    /// publisher models). The proxy does NOT auto-construct the
    /// regional URL — that's an `--upstream` decision the operator
    /// makes once at startup. This flag is exposed for structured
    /// logging + observability so dashboards can group Vertex traffic
    /// by region without parsing the upstream URL.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_VERTEX_REGION`
    /// env var → default (`us-central1`).
    #[arg(
        long = "vertex-region",
        env = "HEADROOM_PROXY_VERTEX_REGION",
        default_value = "us-central1"
    )]
    pub vertex_region: String,

    /// Phase D PR-D4: OAuth scope to request from GCP ADC. Defaults
    /// to `cloud-platform`, the broad scope `gcloud` itself uses for
    /// ADC. Operators with tighter IAM postures can scope down to
    /// `cloud-platform.read-only` etc., but Vertex `:rawPredict`
    /// requires write so most deployments use the default.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_VERTEX_ADC_SCOPE`
    /// env var → default (`cloud-platform`).
    #[arg(
        long = "vertex-adc-scope",
        env = "HEADROOM_PROXY_VERTEX_ADC_SCOPE",
        default_value = "https://www.googleapis.com/auth/cloud-platform"
    )]
    pub vertex_adc_scope: String,

    /// Mount the native Vertex `:rawPredict` / `:streamRawPredict`
    /// route. That route replaces the caller's `Authorization` with a
    /// bearer from this host's Google ADC and does not authenticate the
    /// caller, so only enable it where every caller that can reach
    /// `--listen` may use that identity. Default `false`: Vertex paths
    /// fall through to the catch-all with the caller's own headers.
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_ENABLE_VERTEX_NATIVE`
    /// env var → default (`false`).
    #[arg(
        long = "enable-vertex-native",
        env = "HEADROOM_PROXY_ENABLE_VERTEX_NATIVE",
        default_value_t = false,
        action = clap::ArgAction::Set,
    )]
    pub enable_vertex_native: bool,

    /// Let the native Vertex route attach the ADC bearer when
    /// `--upstream` is not an `https://*.googleapis.com` host (a local
    /// emulator or a gateway that forwards to Vertex). Default `false`:
    /// the route refuses such requests and no token is fetched.
    ///
    /// Source priority: CLI flag →
    /// `HEADROOM_PROXY_VERTEX_ALLOW_NON_GOOGLE_UPSTREAM` env var →
    /// default (`false`).
    #[arg(
        long = "vertex-allow-non-google-upstream",
        env = "HEADROOM_PROXY_VERTEX_ALLOW_NON_GOOGLE_UPSTREAM",
        default_value_t = false,
        action = clap::ArgAction::Set,
    )]
    pub vertex_allow_non_google_upstream: bool,

    /// Native savings stats: record per-request savings/cost
    /// telemetry and serve `/stats`, `/stats/timeseries`,
    /// `/stats/events`, and `/dashboard`. When disabled, nothing is
    /// recorded and those paths fall through to the catch-all
    /// forwarder (i.e. they reach the upstream, matching the
    /// pre-feature behaviour).
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_STATS` env var →
    /// default (`false`).
    #[arg(
        long = "stats",
        env = "HEADROOM_PROXY_STATS",
        default_value_t = false,
        action = clap::ArgAction::Set,
    )]
    pub stats: bool,

    /// Where the savings ledger persists its state. When unset, the
    /// proxy uses `$HEADROOM_WORKSPACE_DIR/native_stats.json` when
    /// that env var is set (how the Python proxy resolves its
    /// workspace), else `~/.headroom/native_stats.json`; if no home
    /// directory can be resolved, stats stay in-memory (logged).
    ///
    /// Source priority: CLI flag → `HEADROOM_PROXY_STATS_PATH`
    /// env var → workspace-derived default.
    #[arg(long = "stats-path", env = "HEADROOM_PROXY_STATS_PATH")]
    pub stats_path: Option<std::path::PathBuf>,
}

fn parse_duration(s: &str) -> Result<Duration, String> {
    humantime::parse_duration(s).map_err(|e| format!("invalid duration `{s}`: {e}"))
}

fn parse_rollout_channel(value: &str) -> Result<String, String> {
    value
        .parse::<RolloutChannel>()
        .map(|channel| channel.as_str().to_owned())
        .map_err(|_| {
            format!("unknown rollout channel `{value}` (valid: stable, beta, canary, dev)")
        })
}

fn parse_rollout_features(value: &str) -> Result<String, String> {
    let valid = feature_names();
    let unknown: Vec<_> = split_feature_names(value)
        .into_iter()
        .filter(|name| !valid.contains(name.as_str()))
        .collect();
    if unknown.is_empty() {
        Ok(value.to_owned())
    } else {
        Err(format!(
            "unknown rollout feature(s): {}; valid: {}",
            unknown.join(", "),
            valid.into_iter().collect::<Vec<_>>().join(", ")
        ))
    }
}

fn parse_bytes(s: &str) -> Result<u64, String> {
    s.parse::<bytesize::ByteSize>()
        .map(|b| b.as_u64())
        .map_err(|e| format!("invalid byte size `{s}`: {e}"))
}

/// Resolved configuration used by the running server.
#[derive(Debug, Clone)]
pub struct Config {
    /// Runtime rollout state resolved from CLI/env.
    pub rollout: RolloutSnapshot,
    pub listen: SocketAddr,
    /// Gate the Prometheus `/metrics` endpoint to loopback clients.
    /// Default `false`; recommend `true` when `listen` is non-loopback.
    pub metrics_require_loopback: bool,
    /// Inbound token required from non-loopback peers (`None` = no gate).
    pub proxy_token: Option<ProxyToken>,
    pub upstream: Url,
    pub upstream_timeout: Duration,
    pub upstream_connect_timeout: Duration,
    pub max_body_bytes: u64,
    pub log_level: String,
    pub rewrite_host: bool,
    /// Upstream is the Headroom Python proxy (`--python-upstream`).
    pub python_upstream: bool,
    /// Peer networks whose `X-Forwarded-Proto` is trusted.
    pub trusted_gateway_cidrs: TrustedGatewayCidrs,
    /// Hostname origins browsers may use for this proxy.
    pub trusted_browser_origins: TrustedBrowserOrigins,
    pub graceful_shutdown_timeout: Duration,
    /// Master switch for the LLM compression interceptor. When `false`,
    /// the proxy is pure streaming passthrough and never buffers a body.
    pub compression: bool,
    /// Effective ceiling for compression-time body buffering.
    /// Inherits `max_body_bytes` when not overridden. Bodies larger
    /// than this still forward, just unchanged.
    pub compression_max_body_bytes: u64,
    /// Policy mode for compression on `/v1/messages`. `Off` is
    /// byte-faithful passthrough; `LiveZone` routes the request
    /// through the headroom-core live-zone dispatcher, which
    /// compresses eligible live-zone blocks via its per-content-type
    /// compressor table.
    pub compression_mode: CompressionMode,
    /// Whether the live-zone dispatcher derives `frozen_message_count`
    /// automatically from customer `cache_control` markers. PR-A4
    /// adds the derivation function (`compute_frozen_count`); Phase
    /// B's dispatcher consumes the resolved value here.
    pub cache_control_auto_frozen: CacheControlAutoFrozen,
    /// Phase F PR-F2.1: gate per-auth-mode `CompressionPolicy`
    /// enforcement. `Enabled` by default (from c5/5 onward).
    pub auth_mode_policy_enforcement: AuthModePolicyEnforcement,
    /// Whether to strip internal `x-headroom-*` headers from
    /// upstream-bound requests. PR-A5 default-on guard against
    /// fingerprinting / leakage of internal flags.
    pub strip_internal_headers: StripInternalHeaders,
    /// Session-sticky provider beta headers (parity port of the
    /// Python `SessionBetaTracker`, PR-A6). Default `enabled`.
    pub beta_header_sticky: BetaHeaderSticky,
    /// PR-C4: enable the `/v1/responses` streaming pipeline (SSE
    /// state-machine + telemetry tee). Default `true`.
    pub enable_responses_streaming: bool,
    /// PR-C4: enable the `/v1/conversations*` passthrough surface
    /// (per-route axum handlers with explicit instrumentation).
    /// Default `true`. Strictly an instrumentation switch — does
    /// NOT gate compression of conversation items (that's
    /// C5+/B-phase territory).
    pub enable_conversations_passthrough: bool,
    /// PR-D1: enable the native Bedrock InvokeModel route. Default
    /// `false`. When disabled, the explicit Rust handlers are not
    /// mounted; operators relying on the Python LiteLLM converter
    /// keep their existing path.
    pub enable_bedrock_native: bool,
    /// PR-D1: AWS region used to sign Bedrock requests + (when no
    /// explicit endpoint is set) derive the Bedrock endpoint URL.
    pub bedrock_region: String,
    /// PR-D1: Bedrock endpoint base URL. `None` means
    /// "derive from region" (`https://bedrock-runtime.{region}.amazonaws.com`).
    pub bedrock_endpoint: Option<Url>,
    /// PR-D1: optional AWS profile name. When `None`, the default
    /// credential chain (env → `[default]` profile → IMDS) is used.
    pub aws_profile: Option<String>,
    /// PR-D2: validate prelude + message CRC32 on inbound Bedrock
    /// EventStream frames. Default `true`. Off only for debugging.
    pub bedrock_validate_eventstream_crc: bool,
    /// PR-D4: GCP Vertex region tag (e.g. `us-central1`). Surfaced
    /// in structured logs only — the actual upstream URL comes from
    /// `Config::upstream`. Operators set this so observability
    /// dashboards can group Vertex traffic by region.
    pub vertex_region: String,
    /// PR-D4: GCP ADC OAuth scope used when fetching the bearer
    /// token. Default `https://www.googleapis.com/auth/cloud-platform`.
    pub vertex_adc_scope: String,
    /// Mount the native Vertex route. Default `false`.
    pub enable_vertex_native: bool,
    /// Attach the ADC bearer even when `upstream` is not a Google API
    /// host. Default `false`.
    pub vertex_allow_non_google_upstream: bool,
    /// Native savings stats: record per-request telemetry and serve
    /// `/stats`, `/stats/timeseries`, `/stats/events`, `/dashboard`.
    pub stats: bool,
    /// Ledger persistence path. `None` keeps stats in-memory.
    pub stats_path: Option<std::path::PathBuf>,
}

impl Config {
    pub fn from_cli(args: CliArgs) -> Self {
        let mut explicit_features = Vec::new();
        if args.enable_responses_streaming {
            explicit_features.push(Feature::OpenAiResponsesStreaming);
        }
        if args.enable_bedrock_native == Some(true) {
            explicit_features.push(Feature::NativeBedrock);
        }
        // Preserve the pre-rollout rollback controls as legacy disables: a
        // false flag must win over a default or a `--features` request.
        // An omitted Bedrock flag leaves the decision to the rollout.
        let mut disabled_features = split_feature_names(&args.disable_features);
        if !args.enable_responses_streaming {
            disabled_features.push(Feature::OpenAiResponsesStreaming.spec().name.to_owned());
        }
        if args.enable_bedrock_native == Some(false) {
            disabled_features.push(Feature::NativeBedrock.spec().name.to_owned());
        }
        let rollout = RolloutSnapshot::from_parts_with_explicit(
            &args.rollout_channel,
            &args.features,
            &disabled_features.join(","),
            args.unsafe_allow_unstable_features,
            &explicit_features,
        );
        let rewrite_host = if args.no_rewrite_host {
            false
        } else {
            args.rewrite_host
        };
        let compression_max_body_bytes = args
            .compression_max_body_bytes
            .unwrap_or(args.max_body_bytes);
        Self {
            rollout: rollout.clone(),
            listen: args.listen,
            metrics_require_loopback: args.metrics_require_loopback,
            proxy_token: args.proxy_token.as_deref().and_then(ProxyToken::new),
            upstream: args.upstream,
            upstream_timeout: args.upstream_timeout,
            upstream_connect_timeout: args.upstream_connect_timeout,
            max_body_bytes: args.max_body_bytes,
            log_level: args.log_level,
            rewrite_host,
            python_upstream: args.python_upstream,
            trusted_gateway_cidrs: args.trusted_gateway_cidrs,
            trusted_browser_origins: TrustedBrowserOrigins::from_lists(&[
                &args.ws_origins,
                &args.cors_origins,
            ]),
            graceful_shutdown_timeout: args.graceful_shutdown_timeout,
            compression: args.compression,
            compression_max_body_bytes,
            compression_mode: args.compression_mode,
            cache_control_auto_frozen: args.cache_control_auto_frozen,
            auth_mode_policy_enforcement: args.auth_mode_policy_enforcement,
            strip_internal_headers: args.strip_internal_headers,
            beta_header_sticky: args.beta_header_sticky,
            enable_responses_streaming: rollout.is_enabled(
                Feature::OpenAiResponsesStreaming,
                args.enable_responses_streaming,
            ),
            enable_conversations_passthrough: args.enable_conversations_passthrough,
            enable_bedrock_native: rollout.is_enabled(
                Feature::NativeBedrock,
                args.enable_bedrock_native == Some(true),
            ),
            bedrock_region: args.bedrock_region,
            bedrock_endpoint: args.bedrock_endpoint,
            aws_profile: args.aws_profile,
            bedrock_validate_eventstream_crc: args.bedrock_validate_eventstream_crc,
            vertex_region: args.vertex_region,
            vertex_adc_scope: args.vertex_adc_scope,
            enable_vertex_native: args.enable_vertex_native,
            vertex_allow_non_google_upstream: args.vertex_allow_non_google_upstream,
            stats: args.stats,
            stats_path: args.stats_path.or_else(default_stats_path),
        }
    }

    /// Test/library helper. Compression off by default — match
    /// production-default behaviour so existing tests stay unchanged.
    pub fn for_test(upstream: Url) -> Self {
        Self {
            rollout: RolloutSnapshot::default(),
            listen: "127.0.0.1:0".parse().unwrap(),
            // Off by default in tests: the metrics integration tests
            // scrape `/metrics` and assert 200, and oneshot-style tests
            // carry no `ConnectInfo`. Tests that exercise the gate set
            // this to `true` explicitly.
            metrics_require_loopback: false,
            proxy_token: None,
            upstream,
            upstream_timeout: Duration::from_secs(60),
            upstream_connect_timeout: Duration::from_secs(5),
            max_body_bytes: 100 * 1024 * 1024,
            log_level: "warn".into(),
            rewrite_host: true,
            python_upstream: false,
            trusted_gateway_cidrs: TrustedGatewayCidrs::default(),
            trusted_browser_origins: TrustedBrowserOrigins::default(),
            graceful_shutdown_timeout: Duration::from_secs(5),
            compression: false,
            compression_max_body_bytes: 100 * 1024 * 1024,
            compression_mode: CompressionMode::Off,
            // Match production default so the cache-control walker is
            // exercised under test without per-test opt-in.
            cache_control_auto_frozen: CacheControlAutoFrozen::Enabled,
            // F2.1 c5/5: enforcement is ON by default in production
            // (Config::from_cli inherits the CliArgs default which is
            // `Enabled`). For tests, we keep `Disabled` so the
            // existing PAYG-shaped test expectations stay green
            // without per-test opt-out — F2.1's regression tests
            // opt-IN to enforcement explicitly. If you're writing a
            // new test that needs to exercise the enforcement-on
            // path, set this field to `Enabled` in your test setup.
            auth_mode_policy_enforcement: AuthModePolicyEnforcement::Disabled,
            // Production default: strip internal `x-headroom-*` headers
            // from upstream-bound requests. Tests opt out per-case via
            // `start_proxy_with`.
            strip_internal_headers: StripInternalHeaders::Enabled,
            // Production default: sticky beta-header union per
            // conversation (Python-parity). Tests opt out per-case.
            beta_header_sticky: BetaHeaderSticky::Enabled,
            // PR-C4: streaming pipeline + conversations passthrough
            // both default-on so tests exercise the same paths
            // production traffic will hit.
            enable_responses_streaming: true,
            enable_conversations_passthrough: true,
            // PR-D1: bedrock route on so tests exercise it without
            // per-test opt-in (production default is off). Tests that set
            // `bedrock_endpoint` to a wiremock URL get the full
            // sign-and-forward path.
            enable_bedrock_native: true,
            bedrock_region: "us-east-1".to_string(),
            bedrock_endpoint: None,
            aws_profile: None,
            // PR-D2: production default — validate every CRC. Tests
            // that exercise corruption paths flip this off per-case.
            bedrock_validate_eventstream_crc: true,
            // PR-D4: default Vertex region (used for log tagging
            // only; the upstream URL is `upstream`).
            vertex_region: "us-central1".to_string(),
            vertex_adc_scope: "https://www.googleapis.com/auth/cloud-platform".to_string(),
            // Vertex route on, against the wiremock upstream, so tests
            // exercise it without per-test opt-in (production default
            // is off for both, see `CliArgs`).
            enable_vertex_native: true,
            vertex_allow_non_google_upstream: true,
            // Stats on (routes mounted, recording active) but
            // in-memory: tests never touch a real home directory.
            stats: true,
            stats_path: None,
        }
    }
}

/// Default persistence location for the savings ledger. Honours the
/// same `HEADROOM_WORKSPACE_DIR` override the Python proxy uses for
/// its workspace, falling back to `~/.headroom`. `None` (no home
/// resolvable) keeps stats in-memory.
fn default_stats_path() -> Option<std::path::PathBuf> {
    if let Ok(dir) = std::env::var("HEADROOM_WORKSPACE_DIR") {
        let dir = dir.trim();
        if !dir.is_empty() {
            // Tilde-expand, matching the Python proxy's
            // `workspace_dir()` semantics (its tests pin
            // `HEADROOM_WORKSPACE_DIR=~/custom` → `$HOME/custom`).
            let expanded = if let Some(rest) = dir.strip_prefix("~/") {
                match home_dir() {
                    Some(home) => home.join(rest),
                    None => return None,
                }
            } else {
                std::path::PathBuf::from(dir)
            };
            return Some(expanded.join("native_stats.json"));
        }
    }
    Some(home_dir()?.join(".headroom").join("native_stats.json"))
}

fn home_dir() -> Option<std::path::PathBuf> {
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .or_else(|| std::env::var("USERPROFILE").ok())
        .map(std::path::PathBuf::from)
}

#[cfg(test)]
mod rollout_input_tests {
    use super::*;

    #[test]
    fn explicit_rollout_inputs_are_strict_and_diagnosable() {
        assert_eq!(parse_rollout_channel("CANARY").unwrap(), "canary");
        assert!(parse_rollout_channel("stabel")
            .unwrap_err()
            .contains("unknown rollout channel"));
        assert!(parse_rollout_features("native-bedrock").is_ok());
        let error = parse_rollout_features("native_bedrok").unwrap_err();
        assert!(error.contains("native_bedrok"));
        assert!(error.contains("native_bedrock"));
    }

    #[test]
    fn legacy_false_flags_remain_effective_rollout_disables() {
        let args = CliArgs::try_parse_from([
            "headroom-proxy",
            "--upstream",
            "http://127.0.0.1:9",
            "--enable-responses-streaming",
            "false",
            "--enable-bedrock-native",
            "false",
        ])
        .unwrap();

        let config = Config::from_cli(args);

        for feature in [Feature::OpenAiResponsesStreaming, Feature::NativeBedrock] {
            let decision = config.rollout.decision(feature);
            assert!(!decision.enabled);
            assert!(decision.disabled);
            assert_eq!(
                decision.reason,
                headroom_core::rollout::FeatureDecisionReason::Disabled
            );
        }
        assert!(!config.enable_responses_streaming);
        assert!(!config.enable_bedrock_native);
    }

    #[test]
    fn native_bedrock_is_off_by_default_and_follows_rollout_requests() {
        let parse = |extra: &[&str]| {
            let mut argv = vec!["headroom-proxy", "--upstream", "http://127.0.0.1:9"];
            argv.extend_from_slice(extra);
            Config::from_cli(CliArgs::try_parse_from(argv).unwrap())
        };
        assert!(!parse(&[]).enable_bedrock_native);
        assert!(parse(&["--features", "native_bedrock"]).enable_bedrock_native);
        assert!(parse(&["--enable-bedrock-native", "true"]).enable_bedrock_native);
        assert!(
            !parse(&[
                "--features",
                "native_bedrock",
                "--disable-features",
                "native_bedrock"
            ])
            .enable_bedrock_native
        );
        assert!(
            !parse(&[
                "--features",
                "native_bedrock",
                "--enable-bedrock-native",
                "false"
            ])
            .enable_bedrock_native
        );
    }

    #[test]
    fn trusted_gateway_cidrs_parse_from_cli_and_default_empty() {
        let base = ["headroom-proxy", "--upstream", "http://127.0.0.1:9"];
        let default_config = Config::from_cli(CliArgs::try_parse_from(base).unwrap());
        assert!(default_config.trusted_gateway_cidrs.is_empty());

        let configured = Config::from_cli(
            CliArgs::try_parse_from([
                "headroom-proxy",
                "--upstream",
                "http://127.0.0.1:9",
                "--trusted-gateway-cidrs",
                "10.0.0.0/8, fd00::/8",
            ])
            .unwrap(),
        );
        assert!(configured
            .trusted_gateway_cidrs
            .contains("10.1.2.3".parse().unwrap()));
        assert!(configured
            .trusted_gateway_cidrs
            .contains("fd00::1".parse().unwrap()));
        assert!(!configured
            .trusted_gateway_cidrs
            .contains("203.0.113.9".parse().unwrap()));

        // Shared env accepts Python's dotted IPv4 netmasks and hostmasks.
        let dotted = Config::from_cli(
            CliArgs::try_parse_from([
                "headroom-proxy",
                "--upstream",
                "http://127.0.0.1:9",
                "--trusted-gateway-cidrs",
                "192.0.2.5/255.255.255.0, 198.51.100.7/0.0.0.255",
            ])
            .unwrap(),
        );
        assert!(dotted
            .trusted_gateway_cidrs
            .contains("192.0.2.40".parse().unwrap()));
        assert!(dotted
            .trusted_gateway_cidrs
            .contains("198.51.100.40".parse().unwrap()));
        assert!(!dotted
            .trusted_gateway_cidrs
            .contains("192.0.3.40".parse().unwrap()));

        let error = CliArgs::try_parse_from([
            "headroom-proxy",
            "--upstream",
            "http://127.0.0.1:9",
            "--trusted-gateway-cidrs",
            "10.0.0.0/33",
        ])
        .unwrap_err();
        assert!(error.to_string().contains("10.0.0.0/33"));
    }

    #[test]
    fn native_stats_require_explicit_opt_in() {
        let base = ["headroom-proxy", "--upstream", "http://127.0.0.1:9"];
        let default_config = Config::from_cli(CliArgs::try_parse_from(base).unwrap());
        assert!(!default_config.stats);

        let enabled = Config::from_cli(
            CliArgs::try_parse_from([
                "headroom-proxy",
                "--upstream",
                "http://127.0.0.1:9",
                "--stats=true",
            ])
            .unwrap(),
        );
        assert!(enabled.stats);
    }
}
