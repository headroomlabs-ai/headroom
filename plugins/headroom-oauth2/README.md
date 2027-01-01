# headroom-oauth2

Generic **OAuth2 client-credentials** upstream-auth extension for the
[Headroom](https://github.com/headroomlabs-ai/headroom) proxy.

When Headroom routes to an OpenAI-compatible backend that is protected by an
OAuth2 client-credentials flow (enterprise AI gateways, Azure AD / Entra, Okta,
Auth0, Keycloak, Cognito, …), this extension mints a bearer token from a
configurable token endpoint, caches + refreshes it (single-flight), and injects
`Authorization: Bearer <token>` on each upstream request. Optional static upstream
headers are sent via litellm. **Fully vendor-neutral — no provider is hard-coded.**

It plugs into Headroom's public `headroom.proxy_extension` entry-point seam, so it
is fully out-of-tree and opt-in.

## Install & enable
```bash
pip install headroom-oauth2
headroom proxy --backend litellm-openai --proxy-extension oauth2
```

## Configure (env; no-op unless HEADROOM_OAUTH2_TOKEN_URL is set)
| Env | Meaning |
|-----|---------|
| `HEADROOM_OAUTH2_TOKEN_URL` | token endpoint (client_credentials grant) |
| `HEADROOM_OAUTH2_CLIENT_ID` / `_CLIENT_SECRET` | credentials (secrets) |
| `HEADROOM_OAUTH2_SCOPES` | space/comma-separated scopes |
| `HEADROOM_OAUTH2_AUDIENCE` | optional audience |
| `HEADROOM_OAUTH2_GRANT_TYPE` | default `client_credentials` |
| `HEADROOM_OAUTH2_AUTH_STYLE` | `post` (form creds) or `basic` (HTTP Basic) |
| `HEADROOM_OAUTH2_HEADERS` | static upstream headers, `K=V,K2=V2` |

Tokens are minted with the standard library (`urllib`, system cert store), which
works behind corporate SSL-inspection where bundled-root TLS stacks fail.


**Effective backends:** the injected bearer reaches the upstream only for OpenAI-compatible /
passthrough litellm providers. `bedrock` / `vertex` / `sagemaker` authenticate from env and
ignore it, so this extension is a no-op there (it logs a warning at startup). On a
non-passthrough LiteLLM backend, a client-supplied model keeps the backend's provider
prefix (e.g. `azure/...`), so it cannot switch egress to another LiteLLM provider.

**Transport:** `token_url` must be `https` (loopback `http` is allowed for tests; set
`HEADROOM_OAUTH2_ALLOW_INSECURE=1` to override). Tokens are minted with the standard library
(`urllib`, system cert store), so a corporate-injected CA is trusted without bundling roots.

**Startup:** with `HEADROOM_OAUTH2_TOKEN_URL` set but the rest of the config invalid (non-`https`
token URL, missing client id/secret, unparseable `TIMEOUT`/`SKEW`), the proxy **refuses to
start** rather than running without the middleware and relaying the client's own `Authorization`
upstream. The extension marks its `install()` `fail_closed` for that; a core too old to honour
the marker logs a warning and starts without it.

## What gets the upstream bearer

The minted token is injected only on requests that **go upstream**. Routes the
proxy answers itself — `/health`, `/livez`, `/readyz`, `/stats*`, `/metrics`,
`/quota`, `/settings*`, `/dashboard*`, `/admin/*`, `/debug/*`, `/v1/compress*`,
`/v1/usage`, `/v1/retrieve*`, `/v1/telemetry*`, `/v1/toin*`, `/v1/feedback*`,
and any extension route under `/ext/` — are passed through untouched, so an
unreachable IdP never turns a health probe into a 502 and management calls never
cost a token mint. A `/p/<project>/` base-URL prefix is stripped before the
check.

Requires `headroom-ai` ≥ 0.40, where extension middleware runs inside the
proxy's `HEADROOM_PROXY_TOKEN` gate: clients may then authenticate with
`Authorization: Bearer <proxy token>` and the gate checks it before this
extension replaces it with the upstream bearer.

The destination is checked as well: a request with `x-headroom-base-url` gets the
bearer only when that URL's resolved origin (scheme, hostname, effective port)
matches an upstream configured for the proxy (`--openai-api-url` /
`OPENAI_TARGET_API_URL`, `--anthropic-api-url` / `ANTHROPIC_TARGET_API_URL`,
`ANTHROPIC_FOUNDRY_BASE_URL`, the OMLX envs, `OPENAI_API_BASE` for a LiteLLM
backend, or a built-in provider default). Client-routing headers that pick a
different provider (`ChatGPT-Account-ID` / Codex auth, Grok headers/UA,
`x-goog-api-key`) get the bearer only when the selected target is explicitly
configured. For any other host the request is forwarded untouched — no minted
bearer, no static `HEADROOM_OAUTH2_HEADERS` and no token mint. Static headers are
installed on LiteLLM's backend headers only and never follow a client-chosen base
URL.

Some destinations are only known once a handler has read the request (Cloud Code's
stream route sends `"requestType": "agent"` and `"userAgent": "antigravity"` bodies to
the Antigravity sandbox host). So the final URL of every upstream HTTP request is
checked again as it is sent. If its origin is not a configured upstream or a provider
default, the minted bearer is taken off and the client's own `Authorization` is put
back. To use the bearer with the sandbox, set
`CLOUDCODE_TARGET_API_URL=https://daily-cloudcode-pa.sandbox.googleapis.com`.
