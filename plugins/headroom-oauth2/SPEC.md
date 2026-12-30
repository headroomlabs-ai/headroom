# Spec — `headroom-oauth2` (generic OAuth2 client-credentials upstream auth)

## Summary

A vendor-neutral proxy extension (registers on Headroom's `headroom.proxy_extension` seam) that
mints an OAuth2 **client-credentials** (RFC 6749 §4.4) bearer from a configured token endpoint and
injects it as the upstream `Authorization` on every proxied request. Lets Headroom front any
gateway that requires a minted machine token (not a static API key) — with **zero core changes**
and **no vendor specifics** (the gateway is entirely config/env).

It complements `#510` (env-var auth), which assumes a long-lived static key; this covers the
"mint-then-refresh a short-lived token" case.

## API surface (config / CLI / env)

Opt-in only, via Headroom's existing flags — **no new CLI flags**:

    headroom proxy --backend litellm-openai --proxy-extension oauth2
    # or HEADROOM_PROXY_EXTENSIONS=oauth2

All configuration is env (12-factor; nothing baked in):

| Env var | Required | Meaning |
|---|---|---|
| `HEADROOM_OAUTH2_TOKEN_URL` | yes (else no-op) | OAuth2 token endpoint; must be `https` (loopback `http` allowed for tests) |
| `HEADROOM_OAUTH2_CLIENT_ID` / `_CLIENT_SECRET` | yes | client credentials |
| `HEADROOM_OAUTH2_SCOPES` | no | space/comma-separated scopes |
| `HEADROOM_OAUTH2_AUDIENCE` | no | `audience` form param |
| `HEADROOM_OAUTH2_RESOURCE` | no | RFC 8707 target `resource` form param |
| `HEADROOM_OAUTH2_GRANT_TYPE` | no | default `client_credentials` |
| `HEADROOM_OAUTH2_AUTH_STYLE` | no | `post` (form creds) or `basic` (HTTP Basic) |
| `HEADROOM_OAUTH2_HEADERS` | no | static upstream headers, `K=V,K2=V2` (control chars rejected) |
| `HEADROOM_OAUTH2_TIMEOUT` / `_SKEW` | no | token request timeout / pre-expiry refresh skew (s) |
| `HEADROOM_OAUTH2_ALLOW_INSECURE` | no | `1` to allow a non-loopback `http` token_url (discouraged) |

Public Python API: `OAuth2ClientCredentials`, `OAuth2Middleware`, `OAuth2Error`, `install`,
`provider_from_env`, `parse_headers`.

## Changes to existing behavior / defaults / compatibility

- **None unless explicitly enabled.** The entry point is dormant until `--proxy-extension oauth2`
  is passed, and even then a **no-op** unless `HEADROOM_OAUTH2_TOKEN_URL` is set.
- When active, it **overwrites the request `Authorization` header** with the minted bearer before
  the backend runs. The client's own `Authorization` is intentionally replaced (the proxy
  authenticates to the gateway on the client's behalf); other headers such as `x-api-key` are
  forwarded as before. *Compatibility note:* because the request then carries a bearer, Headroom
  classifies it as OAuth-mode auth — same as supplying a bearer yourself; no new classification
  path.
- A request carrying the client-chosen `x-headroom-base-url` header gets the minted bearer only
  when every value's parsed origin (scheme, hostname, effective port) matches an upstream
  configured for the proxy (`openai_api_url` / `OPENAI_TARGET_API_URL`, `anthropic_api_url`,
  `ANTHROPIC_TARGET_API_URL`, `ANTHROPIC_FOUNDRY_BASE_URL`, the OMLX envs, LiteLLM's
  `OPENAI_API_BASE` when a LiteLLM/any-llm backend is selected, or a built-in provider default).
  Client-routing headers that select a provider (`ChatGPT-Account-ID` / Codex auth, Grok
  `x-xai-token-auth` / UA, `x-goog-api-key`) are accepted only when that selected target is an
  explicitly configured upstream. Any other destination is still proxied, but with no minted
  bearer and no mint: the request is forwarded with its own headers. Lookalike hosts, other
  schemes/ports, userinfo tricks and malformed URLs do not match.
- No change to defaults, the request/response body, model routing, or compression.

## User stories (Given / When / Then)

- **Golden path** — *Given* a proxy started with `--proxy-extension oauth2` and valid
  `TOKEN_URL`/`CLIENT_ID`/`CLIENT_SECRET`, *When* a client sends `/v1/messages`, *Then* the
  extension mints (or reuses a cached) bearer and the upstream receives `Authorization: Bearer
  <minted>` plus any static headers; the client never sees the secret.
- **Edge: token endpoint down** — *Given* an unreachable/erroring `TOKEN_URL`, *When* a request
  arrives, *Then* the proxy returns `502 upstream_auth_error` (no upstream call, no secret/body
  leak) and stays up; the next request retries.
- **Edge: wrong backend** — *Given* `--backend bedrock` (env-auth), *When* the extension installs,
  *Then* it logs a loud warning that the injected bearer will have no effect and to use an
  OpenAI-compatible/passthrough backend.

## Failure modes & recovery

| Failure | Behavior |
|---|---|
| Missing/invalid config at startup | `install()` raises and is marked `fail_closed` -> **proxy refuses to start** (won't start mis-auth'd) |
| Token endpoint unreachable / non-2xx / non-JSON / no `access_token` | `OAuth2Error` -> `502`, per-request, proxy stays up, retried next request |
| `expires_in` = 0/negative/absent | clamped to a positive TTL (never stale, never per-request mint) |
| Concurrent first requests | single-flight lock -> exactly one mint per refresh |
| Malformed `HEADROOM_OAUTH2_HEADERS` (CR/LF) | offending pair dropped with a warning (no header injection) |

Core's default is to log a failed `install()` and keep serving without that
extension — right for an optional feature, wrong here: skipping this middleware
leaves the proxy relaying the client's own `Authorization` upstream. The
extension therefore sets `install.fail_closed = True`, which makes `install_all`
re-raise so startup aborts. That needs a headroom-ai whose
`headroom/proxy/extensions.py` honours the marker; on an older core the flag is
ignored and the proxy starts without the middleware, as it did before #4737.

## Resilience (Docker / native / wrappers / providers / multi-process)

- **Native & Docker:** identical; pure env-driven, std-lib only. Token minted via `urllib` against
  the **system cert store**, so a corporate-injected CA is trusted with no bundled roots (works in
  SSL-inspection networks).
- **Wrappers (`headroom wrap`, agent hooks):** the extension lives at the proxy layer, so anything
  routed through the proxy inherits it transparently.
- **Providers:** effective for OpenAI-compatible / passthrough litellm backends (those that forward
  the request bearer upstream). `bedrock`/`vertex`/`sagemaker` authenticate from env and ignore the
  bearer -> the extension warns and is a no-op there. On a non-passthrough LiteLLM backend a
  client-supplied model stays pinned to the backend's own provider prefix, so it cannot select a
  different LiteLLM provider/egress host.
- **Multi-process (multiple workers):** the token cache is per-process; each worker mints/refreshes
  independently. Acceptable for client-credentials (idempotent, low rate); no shared state, no
  cross-process lock needed. Documented so operators can size token-endpoint rate limits.

## Security & privacy

- Secrets are env-only; **never logged** and **never returned** to the client.
- The IdP error body is **drained, not surfaced** (may echo sensitive context).
- `token_url` is **https-enforced** (loopback exception for tests; explicit opt-out env).
- The minted bearer is sent only to the configured upstream. A client-chosen
  `x-headroom-base-url` that does not resolve to a configured upstream origin gets no bearer
  (and costs no mint); on requests that do receive the bearer the client's inbound `Authorization`
  is replaced, while other headers (e.g. `x-api-key`) are still forwarded as before.
- The deciding check is on the wire: a request hook on the proxy's upstream HTTP clients compares
  each request's final URL with the configured upstream origins and provider defaults (including the
  regional hosts of the default Vertex target). On a mismatch it restores the client's own
  `Authorization`. The bearer may have been minted by then, but it is not sent. The check before
  routing still runs first and avoids that mint when headers or path already decide the host.
  LiteLLM/any-llm backends use their own HTTP clients. The operator's `--backend` gets the bearer; a
  backend that a routing extension's `RouteAdvice` picks does not, and uses that provider's own key.
  The Claude subscription poller never adopts the minted bearer.
- Static `HEADROOM_OAUTH2_HEADERS` are installed on LiteLLM's backend headers only, so they are
  never attached to a client-chosen `x-headroom-base-url` host.

## Observability / logging / telemetry

- `INFO` on install (token_url + auth style, no secrets) and on each mint (`ttl`, scopes).
- `WARNING` on mint failure, env-auth-backend no-op, and dropped malformed static headers.
- No metrics/telemetry emitted; piggybacks on Headroom's existing request logging. (A future
  counter for mint/refresh/failure could be added if maintainers want it.)

## Rollback / migration

- **No migration** — additive and opt-in; existing deployments are unaffected.
- **Instant rollback:** drop `--proxy-extension oauth2` (or unset `HEADROOM_PROXY_EXTENSIONS`), or
  uninstall the package. No state to clean up, no config format changes.

## Dependencies

- **Runtime:** standard library only (no new core dependency). `litellm` is touched **only** if
  `HEADROOM_OAUTH2_HEADERS` is set, and it is already a Headroom backend dependency — declared here
  as the optional `[litellm]` extra, not a hard requirement.
