# Headroom Rust Rewrite — Developer Guide

This document covers the Rust port of Headroom. It is the only new top-level
doc created in Phase 0; longer-form design/plan writeups live elsewhere and
are not versioned in this repo.

## Workspace layout

```
Cargo.toml                       # workspace root
rust-toolchain.toml              # pins stable rustc with rustfmt+clippy
crates/
  headroom-core/                 # library: shared types + transform trait surface
  headroom-proxy/                # binary: axum /healthz (Phase 2 grows this)
  headroom-py/                   # PyO3 cdylib exposing `headroom._core`
  headroom-node/                 # Node-API addon + `headroom-ai-native` npm package
  headroom-parity/               # lib + `parity-run` CLI for Python parity tests
  headroom-simulators/           # binary: deterministic local upstream stub for proxy tests
tests/parity/
  fixtures/<transform>/*.json    # recorded Python outputs (Phase 1 ports match)
  recorder.py                    # Python-side fixture recorder
scripts/record_fixtures.py       # entry point for running the recorder
```

`cargo build --workspace` builds every crate. `default-members` drops
`headroom-py` from `cargo run`/bare-`cargo test` flows so that `cargo test
--workspace` does not try to execute the PyO3 cdylib standalone (it can't
find `libpython` without a Python interpreter hosting it).

## Common commands

`just` is not installed on dev boxes here; a `Makefile` at the repo root
exposes the same targets:

| Target | What it does |
| --- | --- |
| `make test` | `cargo test --workspace` |
| `make test-parity` | Builds `headroom-py` via maturin, runs `parity-run run` |
| `make bench` | `cargo bench --workspace` |
| `make build-proxy` | Release-builds `headroom-proxy`, strips, prints size |
| `make build-wheel` | `maturin build --release -m crates/headroom-py/Cargo.toml` |
| `make test-node` | Builds the `headroom-node` addon and runs its Node tests |
| `make fmt` | `cargo fmt --all` |
| `make lint` | `cargo fmt --check` + `cargo clippy --workspace -- -D warnings` |

## Running the proxy

`headroom-proxy` is a transparent reverse proxy. Phase 1 forwards HTTP/1.1,
HTTP/2, SSE, and WebSocket traffic verbatim to a configured upstream — no
provider logic yet. The intent is that operators run the existing Python
proxy on a private port and put `headroom-proxy` on the public port pointed
at it; end users notice nothing.

```bash
# Build
make build-proxy
./target/release/headroom-proxy --help

# Run in front of the Headroom Python proxy (listens on 127.0.0.1:8787 by default).
# --python-upstream true (or HEADROOM_PROXY_PYTHON_UPSTREAM=true) declares the
# upstream is the Python proxy; leave it off for any other backend.
./target/release/headroom-proxy \
    --upstream http://127.0.0.1:8788 --python-upstream true

# Health checks
curl -s http://127.0.0.1:8787/healthz            # => {"ok":true,...}
curl -s http://127.0.0.1:8787/healthz/upstream   # => 200 if upstream reachable
```

### Operator runbook (Phase 1 cutover)

```bash
# 0. One token for both processes, exported before either starts: the Rust
#    proxy checks it from remote callers, and the Python proxy checks the
#    relay proof the Rust proxy derives from it (see below).
export HEADROOM_PROXY_TOKEN="$(openssl rand -hex 32)"

# 1. Move the Python proxy to a private port (e.g. 8788)
HEADROOM_HOST=127.0.0.1 HEADROOM_PORT=8788 python -m headroom.proxy &  # or your existing launcher

# 2. Run the Rust proxy on the previously-public port (8787) pointing at it.
#    The Python proxy sees every relayed request as coming from 127.0.0.1,
#    so the Rust proxy enforces HEADROOM_PROXY_TOKEN itself, and
#    --python-upstream tells it the upstream is the Python proxy (see below).
./target/release/headroom-proxy --listen 0.0.0.0:8787 \
    --upstream http://127.0.0.1:8788 --python-upstream true &

# 3. End users keep hitting :8787 unchanged, now sending the token. Remote
#    callers reach it through your TLS terminator: the token is a bearer
#    credential and must not cross the network in plaintext. The terminator
#    must keep the client's Host (see "Inbound authentication" below).
# 4. Confirm passthrough, locally and as a remote caller would:
curl -si 'http://127.0.0.1:8787/v1/models'
curl -si -H "X-Headroom-Proxy-Token: $HEADROOM_PROXY_TOKEN" \
    'https://<your-proxy-hostname>/v1/models'
#    (A plaintext http://<lan-ip>:8787 check is only for an isolated test
#    network with a disposable token.)
# 5. Rollback = stop the Rust proxy and rebind Python back to 8787.
```

### Configuration flags

| Flag | Env var | Default | Notes |
| --- | --- | --- | --- |
| `--listen` | `HEADROOM_PROXY_LISTEN` | `127.0.0.1:8787` | bind address; a non-loopback address refuses to start without `HEADROOM_PROXY_TOKEN` unless `HEADROOM_ALLOW_UNAUTHENTICATED_BIND=1` |
| `--proxy-token` | `HEADROOM_PROXY_TOKEN` | (unset) | inbound token required from non-loopback peers (below); prefer the env var |
| `--trusted-gateway-cidrs` | `HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS` | (empty) | comma-separated IPv4/IPv6 peer CIDRs whose `X-Forwarded-Proto` sets the browser-facing scheme on HTTP and WebSocket; loopback peers are always trusted |
| `--ws-origins`, `--cors-origins` | `HEADROOM_WS_ORIGINS`, `HEADROOM_CORS_ORIGINS` | (empty) | comma-separated origins by which browsers reach this proxy under a hostname; an IP address needs no entry, and `*` lists nothing (see the remote dashboard rule below) |
| `--metrics-require-loopback` | `HEADROOM_PROXY_METRICS_REQUIRE_LOOPBACK` | `false` | when set, `/metrics` is served only to loopback peers (403 otherwise); recommended on non-loopback binds |
| `--upstream` | `HEADROOM_PROXY_UPSTREAM` | (required) | base URL the proxy forwards to |
| `--upstream-timeout` |  | `600s` | end-to-end request timeout (long for streams) |
| `--upstream-connect-timeout` |  | `10s` | TCP/TLS connect timeout |
| `--max-body-bytes` |  | `100MB` | for buffered cases; streams bypass |
| `--log-level` |  | `info` | `RUST_LOG`-style filter |
| `--rewrite-host` / `--no-rewrite-host` | | rewrite | rewrite Host to upstream (default) |
| `--python-upstream` | `HEADROOM_PROXY_PYTHON_UPSTREAM` | `false` | the upstream is the Headroom Python proxy: relay non-local callers under `headroom-remote.invalid` over HTTP (WebSocket handshakes keep the upstream's `Host` and rely on the remote marker) and send the relay proof on both (below); leave off for any other backend |
| `--graceful-shutdown-timeout` | | `30s` | wait for in-flight on SIGTERM/SIGINT |
| `--stats` | `HEADROOM_PROXY_STATS` | `true` | native savings stats + `/dashboard` (below) |
| `--stats-path` | `HEADROOM_PROXY_STATS_PATH` | `~/.headroom/native_stats.json` | ledger persistence (honours `HEADROOM_WORKSPACE_DIR`) |
| `--enable-bedrock-native` | `HEADROOM_PROXY_ENABLE_BEDROCK_NATIVE` | (unset: off) | `true` or `--features native_bedrock` mounts `/model/{id}/invoke`, `/converse` and the streaming variants; they sign every request with this host's AWS credentials and do not authenticate the caller |
| `--enable-vertex-native` | `HEADROOM_PROXY_ENABLE_VERTEX_NATIVE` | `false` | mount Vertex `:rawPredict` / `:streamRawPredict`; replaces the caller's `Authorization` with this host's Google ADC bearer (scope `--vertex-adc-scope`) and does not authenticate the caller |
| `--vertex-allow-non-google-upstream` | `HEADROOM_PROXY_VERTEX_ALLOW_NON_GOOGLE_UPSTREAM` | `false` | by default the Vertex route only sends the ADC bearer when `--upstream` is `https://*.googleapis.com`, and answers 502 otherwise |

### Inbound authentication

The Rust proxy connects to the Python proxy from `127.0.0.1`, and the
Python proxy trusts loopback callers (no token needed, and access to
`/admin`, `/debug` and `/settings`). So the Rust proxy applies the same
`HEADROOM_PROXY_TOKEN` rules itself, before anything is forwarded:

- With a token set, a non-loopback peer must send it as
  `X-Headroom-Proxy-Token: <token>` or `Authorization: Bearer <token>`,
  or gets `401 {"error":"unauthorized"}`. Loopback peers that name this
  proxy by a loopback `Host` (`127.0.0.1`, `[::1]`, `localhost`) are
  exempt, as in the Python proxy; so is a loopback peer making an HTTP/1.0
  request with no `Host` at all (a raw client; browsers always send one).
  An HTTP/1.1 request without `Host`, or one whose `Host` is present but
  not readable text, is not exempt. The token is removed from the request
  before it is forwarded (`Authorization` only when it carries the token).
- A loopback peer under any other `Host` (a hosts-file alias, a same-host
  reverse proxy that keeps the public `Host`, or a browser page whose
  hostname was pointed at 127.0.0.1) needs the token too; with no token
  configured it gets `403`.
- With `--python-upstream`, a caller that presented the token (a local one
  too: a client inside a front's container reaches the Python proxy on the
  host from the bridge gateway) is forwarded with `X-Headroom-Front-Proof`, a value derived from the token
  (never the token itself), and only when `--upstream` is a loopback
  address, `localhost`, or a container host alias (`host.docker.internal`,
  `host.containers.internal`, for a front in a container). Python proxies that verify the proof accept it
  in place of the token the front strips, and never forward it upstream, in
  any `HEADROOM_STRIP_INTERNAL_HEADERS` mode. **Set the same
  `HEADROOM_PROXY_TOKEN` for both processes** when the front serves
  non-local callers: a verifying Python proxy refuses what the front
  relays for them otherwise (`403`). The front drops any
  `X-Headroom-Front-Proof` a client sends, and never sends one without
  `--python-upstream`. A request carrying the proof is sent
  directly to `--upstream`, never through an outbound proxy from the
  environment (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`); every other
  request still honors those settings.
- A caller that is not local here (a non-loopback peer, or a loopback
  peer whose `Host` is not a loopback name) is never forwarded over HTTP with a
  `Host` that may name loopback (including scoped IPv6 such as
  `[::1%lo]`), whatever `--rewrite-host` is and whatever the upstream
  name resolves to: that `Host` is replaced with
  `headroom-remote.invalid`, so the Python proxy's local-only routes
  (`/admin`, `/debug`, `/settings`, ...) stay closed to it, with or
  without a token. With `--python-upstream` the relayed `Host` is always
  `headroom-remote.invalid`, even under `--no-rewrite-host`; without it a
  public `Host` kept by `--no-rewrite-host` reaches the backend as sent,
  so a same-host gateway can still route on it. This `Host` rule is
  HTTP only: a relayed WebSocket handshake always carries the upstream's
  own `Host` (the WebSocket client sets it, e.g. `127.0.0.1:8788`), and
  relies on the remote marker below to keep a remote caller from counting
  as local. With `--python-upstream` the relay proof is also sent, but it
  stands in for the proxy token on Python's authentication, not for this
  local-trust check.
- With `--python-upstream`, a remote browser loading the dashboard through the
  front is checked here, because replacing `Host` leaves the Python proxy nothing to
  compare the page's origin with. When every `Sec-Fetch-Site`, `Origin` and
  `Referer` sent says the request comes from the address it was sent to, and
  that address is an IP literal or an origin listed in `HEADROOM_WS_ORIGINS` /
  `HEADROOM_CORS_ORIGINS` (scheme included), the front drops those headers
  before forwarding. Otherwise it leaves them and the Python proxy refuses
  the request, which covers a hostname pointed at this proxy by DNS
  rebinding. No header says "verified", so there is none to forge, and the
  caller stays remote either way.
- `GET /healthz`, `/healthz/upstream`, `/health`, `/livez` and `/readyz`
  stay reachable without the token, and also from a loopback peer under
  a public `Host` when no token is configured (a monitor behind a
  same-host reverse proxy). With a token configured, `GET`/`HEAD
  /api/hello` (the Anthropic SDK's reachability probe, which cannot carry
  the token) is answered locally with an empty `200` and never relayed.
  Without a token it is an ordinary request: relayed upstream from a
  local caller or a remote peer, and refused with `403` from a loopback
  peer under a public `Host`. No other route is exempt.
- A loopback peer under a loopback `Host` is indistinguishable from a
  client on this machine. **A same-host TLS terminator or reverse proxy
  (nginx, Caddy, ...) in front of the Rust proxy must validate the public
  authority explicitly**: it relays only requests whose `Host` (and TLS
  SNI) is its own public name, with that name as `Host`, and refuses every
  other authority itself. Preserving the client's `Host` (`$host`) is not
  validation, because it passes through whatever the client sent. If the
  terminator relays a request whose `Host` is `127.0.0.1` or `localhost`,
  whether it rewrote it or the client sent it, that caller counts as local
  here, skips the token and reaches the Python proxy's local-only routes.
  (A container alias such as `host.docker.internal` is not local to the
  front, which requires the token for it; only the Python proxy trusts
  those names from a loopback peer. The front never forwards a
  caller-chosen alias under `--no-rewrite-host`; a front that reaches the
  Python proxy as `http://host.docker.internal:<port>` must run with
  `--python-upstream true`, so its relayed callers carry
  `headroom-remote.invalid` instead.) Alternatively, have the terminator
  forward to the front on a non-loopback address. For nginx:

  ```nginx
  # WebSocket routes need the upgrade forwarded. Through the Rust proxy they
  # are /v1/live, /v1/codex/live, /backend-api/live, /backend-api/codex/live,
  # /v1/codex/responses, /backend-api/responses, /backend-api/codex/responses.
  # (It mounts /v1/responses for POST only: a WebSocket upgrade there gets 405.)
  map $http_upgrade $connection_upgrade {
      default upgrade;
      ''      close;
  }
  # Any authority other than the public name never reaches the front.
  server {
      listen 443 ssl default_server;
      ssl_reject_handshake on;   # unknown SNI (IP literals, localhost, ...)
      return 444;                # known SNI, other Host: close, no response
  }
  server {
      listen 443 ssl;
      server_name proxy.example.com;     # your public name, nothing else
      ssl_certificate     /etc/ssl/headroom/fullchain.pem;
      ssl_certificate_key /etc/ssl/headroom/privkey.pem;
      location / {
          proxy_pass http://127.0.0.1:8787;
          proxy_set_header Host $host;   # the validated public name
          proxy_http_version 1.1;
          proxy_set_header Upgrade $http_upgrade;
          proxy_set_header Connection $connection_upgrade;
          proxy_buffering off;           # streaming responses
      }
  }
  ```

  Callers of the public name then need the token; any other authority
  (`Host: 127.0.0.1:8787`, `localhost`, `host.docker.internal`, an IP) is
  closed by nginx and never reaches the front. The front logs
  `event=proxy_loopback_listen_with_token` at startup as a reminder when
  it listens on loopback with a token configured.

  Acceptance check for the terminator, run from another machine with no
  token (replace `proxy.example.com` and `<terminator-ip>`):

  ```sh
  # public name, no token: reaches the front, which answers 401
  curl -sS -o /dev/null -w '%{http_code}\n' 'https://proxy.example.com/v1/models'
  # forged Host over the public SNI: closed by the terminator (no response)
  curl -sS -k --resolve proxy.example.com:443:<terminator-ip> \
       -H 'Host: 127.0.0.1:8787' 'https://proxy.example.com/v1/models'
  # IP literal, so no matching SNI: TLS handshake refused
  curl -sS -k 'https://<terminator-ip>/v1/models'
  ```

  Expect `401`, then an empty-reply error, then a TLS handshake failure.
  Any `200`, or a `401` that the front did not issue, means the
  terminator is relaying an authority it should have refused.
- Every request and WebSocket handshake relayed for a caller that is not
  local here carries `X-Headroom-Front-Remote: 1`, in every mode and
  whatever `Host` is sent;
  the front drops any value a client sends. It is not a secret: the Python
  proxy never treats a request carrying it as local (loopback or
  container-alias `Host`), so a remote caller cannot borrow a name the
  Python proxy would trust from the front's loopback connection. Other
  backends can ignore it.
  The Python proxy enforces it only from the release that adds marker
  checks; an older one ignores it and still counts a relayed WebSocket
  handshake (loopback peer, loopback upstream `Host`) as local. The front
  has already required the token from that caller, but the Python side
  grants it local treatment, so upgrade the Python proxy first when
  WebSocket clients reach the front remotely. Upgrade Python first only
  together with the front: a front without relay-proof support sends the
  reserved `Host` but no proof, so an upgraded Python proxy that has a
  token configured answers its remote HTTP callers 403 until the front is
  upgraded too. Do both in one maintenance window.
- A non-loopback `--listen` with no token refuses to start. Set
  `HEADROOM_ALLOW_UNAUTHENTICATED_BIND=1` only when something else
  already restricts who can reach the port.

### Savings stats & dashboard (native)

The Rust proxy records per-request savings/cost telemetry on every
lane it forwards — Anthropic `/v1/messages`, OpenAI Chat/Responses,
all four native Bedrock routes, and Vertex `rawPredict` /
`streamRawPredict` when those are enabled — and serves it locally (never tunnelled
upstream):

```bash
curl -s http://127.0.0.1:8787/stats | jq '.session'         # since-boot totals
curl -s http://127.0.0.1:8787/stats | jq '.lifetime_by_model'
curl -s "http://127.0.0.1:8787/stats/timeseries?bucket=day" | jq '.points[-7:]'
curl -s "http://127.0.0.1:8787/stats/events?limit=5"         # recent-request feed
open http://127.0.0.1:8787/dashboard                          # embedded UI, zero deps
```

Recording is deferred until the response is fully observed, so
streaming output/cache token counts come from the real SSE /
EventStream usage frames. USD figures come from the vendored LiteLLM
price table (`data/model_prices_and_context_window.json`); a model
missing from it records $0 and logs one WARN — refresh via
`scripts/refresh_model_limits.sh`. Input and output are priced
separately (`input_cost_usd` / `output_cost_usd`) because they bill
at different rates — output is typically 4-5x input, so a spend
figure that counted input alone would understate a short-prompt,
long-answer turn by most of its cost. `total_cost_usd` is the sum
and is what `/dashboard` shows as "Spend". Cache savings are NET: the
cache-read discount minus the cache-write premium (writes bill
above list price), floored at $0 per request — a warm-up turn that
only writes is not counted as negative savings, and gross-read
figures that overstate the benefit are never shown. Failed upstreams count as
failures and accrue no savings — as do proxy-side rejections
(missing AWS credentials, SigV4/ADC failures, oversized bodies), so
an operator-side outage reads as a failure spike rather than as
zero traffic. Aggregates (lifetime, per-model, 48 h hourly +
~13 mo daily buckets) persist as one atomic snapshot written off
the hot path every 10 s and on shutdown.

> **What reads 0 today.** Spend, token counts, and prompt-cache
> savings are live. `tokens_saved` / `compression_savings_usd` are
> wired end-to-end but will report 0 on real traffic until the
> live-zone per-type compressors are implemented — the dispatcher
> currently returns `NoCompression` for every well-formed body
> (`live_zone_mode_with_valid_body_returns_no_compression_pr_b2`
> pins that invariant). Nothing needs changing here when they land;
> the numbers start flowing on their own.

> **No auth; exposure is split by tier.** These endpoints bind
> wherever `--listen` points (default `127.0.0.1:8787`) and, for
> loopback peers or with no `HEADROOM_PROXY_TOKEN`, carry no auth, so the payload is split the same way the Python proxy splits
> its own `/stats`:
>
> - **Aggregates** — spend, tokens, per-model/provider rollups,
>   history — are served to any caller that gets past the inbound gate
>   (above), like the Prometheus `/metrics` endpoint next door: with
>   `HEADROOM_PROXY_TOKEN` set, remote callers need the token for these
>   too; without it, they are open to anyone who can reach the port.
> - **Per-request rows** — `recent_requests`, all of `/stats/events`
>   — plus the ledger's filesystem path are served **only to local
>   callers**: loopback peer *and* a loopback `Host` header (the
>   second is the DNS-rebinding defence — a rebound request reaches
>   the proxy *from* loopback, so the peer check alone doesn't hold).
>   Remote callers get `recent_requests: null` and a 404 from
>   `/stats/events`; the dashboard says so rather than erroring.
>
> A request id + model + timestamp is a different sensitivity tier
> from a counter, and `/metrics` never exposes it — so "same as
> /metrics" isn't a licence to hand it to the open internet. Opening
> the local-only tier to a trusted reverse proxy is tracked in
> [#1959](https://github.com/headroomlabs-ai/headroom/issues/1959),
> which is settling that policy for the Python dashboard first; this
> surface should adopt it rather than grow a second scheme.
> `--stats=false` removes the routes entirely.

### Picking the next port: invocation telemetry

Before porting another Python compressor to Rust, check what's actually
running. The Python proxy already exposes per-transform telemetry on
`/stats` (`headroom.proxy.prometheus_metrics`):

```bash
# Top compressors by invocation count (last process lifetime)
curl -s http://127.0.0.1:8788/stats | jq '.compressions_by_strategy'
# {
#   "intelligent_context": 12453,
#   "smart_crusher": 487,
#   "search":         312,
#   "diff":            28,
#   "code":             0,        # ← never fires; safe to defer porting
#   ...
# }

# Per-transform timing (avg/max/count by transform name)
curl -s http://127.0.0.1:8788/stats | jq '.pipeline_timing'

# Token savings attributable to each strategy
curl -s http://127.0.0.1:8788/stats | jq '.tokens_saved_by_strategy'
```

This is the data the audit-cleanup PR (2026-04-30) recommended for
prioritizing the next Python → Rust port. Strategies with zero or
near-zero invocations are deferral candidates; strategies on the hot
path are porting candidates regardless of LOC count.

### Reserved paths

`/healthz` and `/healthz/upstream` are intercepted by the Rust proxy and
**not** forwarded. Operators must not name a real upstream route either of
these. Everything else is a catch-all forward.

## Maturin + Python wiring

`headroom-py` is a PyO3 cdylib that exposes `headroom._core` in Python. The
`extension-module` feature is opt-in so plain `cargo build --workspace` does
not try to link against `libpython` on systems that don't have it.

### First-time setup (clean venv recommended)

```bash
python3.11 -m venv /tmp/hr-rust-venv
source /tmp/hr-rust-venv/bin/activate
pip install maturin
cd crates/headroom-py
maturin develop           # editable dev build, installs headroom._core
cd /tmp                   # IMPORTANT: step out of the repo root first
python -c "from headroom._core import hello; print(hello())"
# => headroom-core
```

> Why `cd /tmp`? The repo root also contains the Python `headroom/` package.
> Running the smoke import from the repo root makes Python resolve `headroom`
> to `./headroom/__init__.py` (the full SDK, which pulls in heavy deps) instead
> of the lightweight namespace package installed by maturin. Tests should
> either run outside the repo root, or ensure `headroom` is installed into
> the same venv (then the maturin-installed `_core.so` lands alongside it and
> both imports resolve).

### Release wheels

```bash
make build-wheel
# wheels land under target/wheels/
```

CI (`.github/workflows/rust.yml`) builds linux-x86_64, macos-arm64, and
macos-x86_64 wheels via `PyO3/maturin-action` and uploads them as artifacts.

## Parity harness

`crates/headroom-parity` owns the Rust-vs-Python oracle:

- JSON fixtures under `tests/parity/fixtures/<transform>/` (schema:
  `{ transform, input, config, output, recorded_at, input_sha256 }`).
- `TransformComparator` trait — one impl per transform. Phase 0 stubs return
  `Err(...)`; the harness flags those as `Skipped`, not panics.
- `parity-run` CLI: `cargo run -p headroom-parity -- run [--only TRANSFORM]`.
- Unit tests in `crates/headroom-parity/src/lib.rs` include a **negative
  test** (`harness_reports_diff_for_divergent_comparator`) proving the
  harness detects mismatched output before any real port lands.

### Recording fresh fixtures

```bash
source .venv/bin/activate           # the main Python SDK venv
python scripts/record_fixtures.py   # uses tests/parity/recorder.py
ls tests/parity/fixtures/*/ | sort | uniq -c
```

The recorder monkey-patches the in-process transform classes (see
`record_all()` in `tests/parity/recorder.py`). It does **not** modify any
file under `headroom/`.

## Known regressions in retired-Python components

The Stage 3b/3c.1b retirements deleted Python source for `DiffCompressor`
and `SmartCrusher` and replaced them with PyO3-delegating shims. The
2026-04-28 audit found that the retirements shipped with subsystems
silently disconnected. This section tracks each gap and its disposition
so they don't regress further or get forgotten.

### SmartCrusher

| Subsystem | State | Tracked by |
|---|---|---|
| TOIN learning loop | **Re-attached 2026-04-28.** Shim's `crush()` and `_smart_crush_content()` now call `toin.record_compression()` after a real compression. Filtered on `strategy != "passthrough"` to ignore JSON re-canonicalization. Best-effort: TOIN failures are logged at debug level and don't break compression. | `tests/test_smart_crusher_toin_attachment.py` |
| CCR marker emission knob | **Honored end-to-end 2026-04-29.** New `enable_ccr_marker: bool` field on Rust `SmartCrusherConfig`; `crush_array` checks it before emitting the `<<ccr:HASH>>` marker text and the CCR store write. Python shim flips it from `ccr_config.enabled and ccr_config.inject_retrieval_marker` — both flags collapse to the same Rust gate, since storing payloads under either off-switch makes no sense. Scope: gates only the row-drop sentinel path; Stage-3c.2 opaque-string CCR substitutions still emit always (no Python equivalent, no production caller asks for suppression). | `tests/test_smart_crusher_toin_attachment.py` + `crates/headroom-core/.../crusher.rs::tests::enable_ccr_marker_*` |
| Custom relevance scorer | **Closed (fail-loud) 2026-04-29.** `relevance_config` and `scorer` constructor args remain in the signature for source compat, but the shim raises `NotImplementedError` when either is non-None — silently dropping a user-supplied scorer is a textbook silent-fallback bug. Full plumbing waits on Stage-3c.2's relevance-crate Python bridge. | `tests/test_smart_crusher_toin_attachment.py::test_custom_*_arg_raises_not_implemented` |
| Per-tool TOIN learning hook | **Re-attached partially.** `_smart_crush_content` accepts `tool_name` and now threads it into the TOIN record. The hook is best-effort — it improves `query_context` aggregation but doesn't drive per-tool overrides yet. | `tests/test_smart_crusher_toin_attachment.py::test_smart_crush_content_records_to_toin` |

### DiffCompressor

| Subsystem | State |
|---|---|
| Adaptive context windows | Honored byte-for-byte (parity fixture-locked). |
| TOIN integration | Never had one — DiffCompressor records via `_record_to_toin` in ContentRouter, which already runs for non-SmartCrusher strategies. No regression. |

### Phase 3e.1 — `signals/` trait module + KeywordDetector (2026-04-29)

The Python `error_detection.py` regex registry was retired and reborn as a
trait + tier system in `crates/headroom-core/src/signals/`. See
`signals/README.md` for the full architecture; the highlights:

- **Per-granularity traits.** `LineImportanceDetector` ships today; future
  `ContentTypeDetector` and `ItemImportanceDetector<I>` will follow as their
  consumers get touched.
- **`Tiered<T>` combinator.** Composition, not inheritance. Future ML
  detectors slot in as new tiers without changes to `KeywordDetector` or
  any caller.
- **One concrete impl.** `KeywordDetector` (aho-corasick) is the only tier
  registered today. **No NoOp/stub impls** — per project no-silent-fallbacks
  rule, future tiers land with their real implementations.
- **Bug fixes baked in.** `ERROR_KEYWORDS` regex now includes
  `timeout|abort|denied|rejected` (previously drifted from the keyword set);
  `token` dropped from `SECURITY_KEYWORDS` (false-positived on every LLM
  metric reference). Both fixed in the Python regex too via the shim that
  recompiles patterns from the Rust-exposed keyword tables.
- **Companion canonical extension path.** `signals/README.md` documents
  the BGE classifier head — a 384-dim → 4-class softmax on top of the
  already-loaded `bge-small-en-v1.5` embedder — as the natural ML tier.
  Two alternatives kept open: distilled tinyBERT in ONNX, logistic
  regression on lexical features.

### Phase 3g (queued) — Compression Pipeline Formalization (issue #315)

Strategic decision 2026-04-29: after Phase 3e (compressor ports) and
Phase 3f (Rust MCP scaffold) wrap, formalize the lossless-then-lossy-
then-CCR ordering as a cross-cutting `CompressionPipeline` orchestrator
+ `LosslessTransform` / `LossyTransform` traits in
`crates/headroom-core/src/pipeline/`. Existing compressors get
refactored as compositions of pluggable transforms. The crucial design
choice — **parsers for structure, models at the prose/structure
boundary** — is captured in issue #315 and
`memory/project_lossless_first_pipeline.md`. Do NOT start coding before
3e/3f finish.

### Watch list (potential regressions, not yet audited)

- `CCRConfig.enabled=False` end-to-end — **closed 2026-04-29**. Both `enabled=False` and `inject_retrieval_marker=False` collapse to the same Rust `enable_ccr_marker=False` gate (no marker, no store write). See the SmartCrusher table above.
- `SmartCrusherConfig.use_feedback_hints=False` — config field is forwarded to Rust but its honoring inside the Rust crusher hasn't been verified against a parity fixture for the disabled path.

When any item above changes, update both this section and the test file. The shim's docstring also references this section — keep them aligned.

## Phase 0 Blockers

These are known limitations for Phase 0. They are tracked here so Phase 1
doesn't rediscover them.

- **`cache_aligner` fixtures**: `CacheAligner.apply()` takes
  `(messages, tokenizer, **kwargs)` — a `Tokenizer` is provider-specific and
  its cheapest `NoopTokenCounter` / `TiktokenTokenCounter` construction still
  requires pulling `headroom.providers.*` which imports the full observability
  stack (opentelemetry, etc). The recorder records `cache_aligner` only if a
  usable tokenizer is cheaply available; otherwise it logs a blocker and
  skips. See `recorder.py::_build_cache_aligner_tokenizer`.
- **`ccr` is not a single class**: The repo has `CCRToolInjector`,
  `CCRResponseHandler`, `CCRToolCall`, `CCRToolResult` etc. rather than a
  single `CCR` class. The recorder targets the encoder-style entry point
  most analogous to the Rust port (`CCRToolInjector.inject_tool` and
  `CCRResponseHandler.parse_response`). If Phase 1 wants a different split
  it should update `recorder.py::record_all` accordingly.
- **Pre-commit hook noise**: `scripts/sync-plugin-versions.py` mutates
  `.claude-plugin/marketplace.json`, `.github/plugin/marketplace.json`, and
  `plugins/headroom-agent-hooks/**/plugin.json` on every commit. Those
  changes are harmless but each commit in Phase 0 picks them up. Phase 1
  does not need to do anything special — just let the hook run.
- **`rust-toolchain.toml`** now pins `channel = "1.95.0"` (previously tracked
  `"stable"`, which let CI drift ahead of local dev boxes — see the file's own
  comment for the 2026-04-27 incident this fixed). Resolved; kept here for
  history.

## Multi-worker deployment — CCR fragmentation

**Status:** two persistent CCR backends are available. The single-`--workers`
recommendation no longer applies once you select a persistent backend.

### Backend selection

`crates/headroom-core/src/ccr/backends/` ships three implementations of
the `CcrStore` trait:

| Backend                | When to use                                 | Persistence | Multi-worker safe          |
| ---------------------- | ------------------------------------------- | ----------- | -------------------------- |
| `InMemoryCcrStore`     | Tests, single-worker prototyping            | No          | No                         |
| `SqliteCcrStore` (default) | Single-instance prod / single-host fleet | Yes (file)  | Yes (sticky session)       |
| `RedisCcrStore` (opt-in)   | Multi-host / horizontally-scaled prod     | Yes (Redis) | Yes (no stickiness needed) |

`backends::from_config` picks one at startup from the operator's
`CcrBackendConfig`. **Init failures surface to the caller**
(`feedback_no_silent_fallbacks.md`) — a misconfigured DB path or
unreachable Redis URL aborts startup rather than silently degrading to
in-memory.

### When does what work?

- **`SqliteCcrStore`** is the default for new deploys. The DB file lives
  on the local disk; multiple workers on the **same host** share it via
  SQLite's WAL-mode locking, so `--workers N` works as long as a sticky
  load balancer routes each session to the same host. Survives proxy
  restarts: a new worker that opens the same DB file recovers every
  in-flight `<<ccr:HASH>>` marker.
- **`RedisCcrStore`** (cfg-gated behind the `redis` feature) is the
  drop-in for **horizontally-scaled** deployments. Every worker on
  every host hits the same Redis instance; no sticky session is
  required at any layer of the LB. Enable with `--features redis` in
  the proxy crate's Cargo build.
- **`InMemoryCcrStore`** is fine for tests and single-worker
  development. Production deployments using it lose every
  `<<ccr:HASH>>` marker on restart and fragment across workers — keep
  it confined to local boxes.

### What goes wrong with the in-memory backend on `--workers N > 1`

Each uvicorn worker is a separate Python process. The following state is
fragmented across workers:

1. **Python `CompressionStore`** — defaults to `SQLiteBackend` at
   `workspace_dir()/ccr_store.db` (restart-safe, shared across workers) when
   `HEADROOM_CCR_BACKEND` is unset or `"sqlite"` (`_create_default_ccr_backend`
   in `headroom/cache/compression_store.py`). Set `HEADROOM_CCR_BACKEND=memory`
   to opt into the per-process `InMemoryBackend` instead — that is the setting
   this section's fragmentation risk actually applies to; the log messages in
   `headroom/proxy/server.py` (see below) still assume in-memory-by-default and
   are stale on this point.
2. **`HeadroomProxy._compression_caches`** (`headroom/proxy/server.py`)
   — per-session `CompressionCache` dict (instance var, always per-worker).
3. **`HeadroomProxy.session_tracker_store`** — per-session prefix-tracker
   state derived from Anthropic's `cache_read_input_tokens` responses
   (instance var, always per-worker).
4. **TOIN learner state** — writes snapshots to `~/.headroom/toin.json` but
   keeps per-process in-memory state; pattern statistics on one worker are not
   visible to others until the next disk flush.

When uvicorn round-robins requests across workers, a session whose
turn-1 landed on worker A may have turn-2 land on worker B. Worker B has
zero knowledge of what worker A did, the `<<ccr:HASH>>` marker resolves
to `None`, and the model sees an opaque directive it can't act on.
Switching to `SqliteCcrStore` (default) or `RedisCcrStore` resolves the
CCR fragmentation; a sticky-session load balancer resolves all of them.

### Detecting it in the wild

The proxy emits a `WARNING`-level log line on startup when `--workers N > 1`.
When `HEADROOM_CCR_BACKEND` is unset (default InMemoryBackend), the warning
includes CCR retrieval failures and suggests setting `HEADROOM_CCR_BACKEND=sqlite`.
When a cross-worker backend is already configured, the warning covers only the
remaining per-worker stores (compression cache, prefix tracker, TOIN, CostTracker).
