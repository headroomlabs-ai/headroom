"""Pure auth-mode and client classification policy."""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass


class AuthMode(str, enum.Enum):
    """Auth-mode classes Headroom routes compression policy through."""

    PAYG = "payg"
    OAUTH = "oauth"
    SUBSCRIPTION = "subscription"


SUBSCRIPTION_UA_PREFIXES: tuple[str, ...] = (
    "claude-cli/",
    "claude-code/",
    "codex-cli/",
    "cursor/",
    "claude-vscode/",
    "github-copilot/",
    "anthropic-cli/",
    "antigravity/",
)


CLIENT_UA_MAP: tuple[tuple[str, str], ...] = (
    ("claude-code/", "claude-code"),
    ("claude-cli/", "claude-code"),
    ("claude-vscode/", "claude-vscode"),
    ("anthropic-cli/", "anthropic-cli"),
    ("codex-cli/", "codex"),
    ("codex-tui/", "codex"),
    ("codex_cli_rs/", "codex"),
    ("codex-browser-use/", "codex"),
    ("codex-computer-use/", "codex"),
    ("codex desktop/", "codex"),
    ("cursor/", "cursor"),
    # Current Grok Build releases send "grok-shell/<version>" (verified against
    # grok 0.2.112); older builds sent "grok/". Deliberately NOT added to
    # SUBSCRIPTION_UA_PREFIXES: API-key grok traffic is pay-per-token and
    # should keep the aggressive compression policy.
    ("grok-shell/", "grok_build"),
    ("grok/", "grok_build"),
    ("zed/", "zed"),
    ("aider/", "aider"),
    ("droid/", "droid"),
    ("opencode/", "opencode"),
    ("github-copilot/", "copilot"),
    ("antigravity/", "antigravity"),
    ("strands-agents/", "strands"),
)


CODEX_RESPONSES_PATH = "/v1/responses"
CODEX_RESPONSES_PATHS: tuple[str, ...] = (
    CODEX_RESPONSES_PATH,
    "/v1/codex/responses",
)


@dataclass(frozen=True)
class AuthSignals:
    """Normalized header signals used by pure auth/client classifiers."""

    user_agent: str = ""
    authorization: str = ""
    x_api_key: str = ""
    x_goog_api_key: str = ""
    x_client: str = ""

    @property
    def user_agent_lower(self) -> str:
        return self.user_agent.lower()


def classify_auth_signals(signals: AuthSignals) -> AuthMode:
    """Classify auth mode from normalized header values."""
    ua_lower = signals.user_agent_lower
    for prefix in SUBSCRIPTION_UA_PREFIXES:
        if prefix in ua_lower:
            return AuthMode.SUBSCRIPTION

    auth = signals.authorization
    # The auth-scheme token ("Bearer") is case-insensitive per RFC 7235 §2.1,
    # so a client sending `Authorization: bearer sk-...` must classify the same
    # as `Bearer`. A case-sensitive `startswith("Bearer ")` sent such a request
    # to the `elif auth:` (OAUTH) fallthrough, misclassifying a PAYG API key —
    # which mis-routes compression policy and mislabels cost/TOIN auth_mode.
    # Only the scheme is case-folded; the credential itself stays case-sensitive.
    scheme, sep, credentials = auth.partition(" ")
    if sep and scheme.lower() == "bearer":
        # RFC 9110 §11.4 allows one or more spaces between the scheme and the
        # credentials; trim them so `Bearer  sk-ant-oat...` still matches.
        token = credentials.lstrip(" ")
        if token.startswith("sk-ant-oat"):
            return AuthMode.OAUTH
        if token.startswith("sk-ant-api") or token.startswith("sk-"):
            return AuthMode.PAYG
        if len(token.split(".")) >= 3:
            return AuthMode.OAUTH
    elif auth:
        return AuthMode.OAUTH

    if signals.x_api_key:
        return AuthMode.PAYG
    if signals.x_goog_api_key:
        return AuthMode.PAYG
    return AuthMode.PAYG


def credential_kind(signals: AuthSignals) -> str:
    """Which kind of credential a request carries: ``oauth``, ``api_key``, ``other`` or ``none``.

    Unlike :func:`classify_auth_signals` this ignores the User-Agent, so a
    Claude Code request on an API key reads ``api_key`` and one on a Claude
    login reads ``oauth``. Only the credential's public prefix or shape is
    looked at; nothing of its value is returned.
    """
    scheme, sep, credentials = signals.authorization.partition(" ")
    if sep and scheme.lower() == "bearer":
        token = credentials.lstrip(" ")
        if token.startswith("sk-ant-oat"):
            return "oauth"
        if token.startswith("sk-"):
            return "api_key"
        if len(token.split(".")) >= 3:
            return "oauth"
    if signals.x_api_key or signals.x_goog_api_key:
        return "api_key"
    return "other" if signals.authorization else "none"


def classify_client_signals(signals: AuthSignals, *, default: str | None = None) -> str | None:
    """Identify the client harness from normalized client signals."""
    explicit = signals.x_client.strip().lower()
    if explicit:
        return explicit
    ua_lower = signals.user_agent_lower
    if not ua_lower:
        return None
    for needle, name in CLIENT_UA_MAP:
        if needle in ua_lower:
            return name
    return default


# Up to three numeric parts, and nothing numeric after them: a date stamp or a
# four-part number is not cut down into a release that never existed.
_UA_VERSION_RE = re.compile(r"\d{1,4}(?:\.\d{1,4}){0,2}(?![.\d])")


def client_version_from_user_agent(user_agent: str) -> tuple[str, str] | None:
    """``(harness, version)`` from a User-Agent such as ``claude-cli/2.1.311``.

    Only the numeric release that directly follows a known harness prefix in
    :data:`CLIENT_UA_MAP` is returned, so nothing else in the header can ride
    along. ``None`` when the harness is unknown or carries no numeric version.
    """
    ua_lower = user_agent.lower()
    for needle, name in CLIENT_UA_MAP:
        at = ua_lower.find(needle)
        if at >= 0:
            match = _UA_VERSION_RE.match(ua_lower, at + len(needle))
            return (name, match.group(0)) if match else None
    return None


def is_codex_responses_path(path: str) -> bool:
    """Return True for OpenAI Responses endpoints and their subpaths."""
    return any(root == path or path.startswith(root + "/") for root in CODEX_RESPONSES_PATHS)


def should_stamp_codex_client_signals(path: str, signals: AuthSignals) -> bool:
    """Whether an unidentified Responses caller should be stamped as Codex."""
    return is_codex_responses_path(path) and classify_client_signals(signals) is None
