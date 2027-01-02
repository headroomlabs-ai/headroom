"""Memory partition identity resolution (WEB-02).

``x-headroom-user-id`` is a partition *hint*, not an authenticated identity. In
the OSS proxy it is honored only for loopback callers (the single-user local
model). For other callers the identity is bound to the proxy token (or the
server's OS user) so a network client cannot select another user's memory.

A caller on a Unix domain socket (``headroom proxy --uds``) has no peer
address, so it is never honored for the header and always resolves to the
default partition. The socket is ``0600``, so that caller is the proxy's own
user, whose partition the default already is; widening header trust to
"missing peer metadata" would let any unusual transport opt in as well.

Multi-tenant deployments (e.g. headroom-managed) replace the default with an
authenticated resolver via :func:`set_identity_resolver`, typically from a
``headroom.proxy_extension`` install hook. This keeps real per-tenant identity —
the enterprise differentiator — out of the OSS proxy while giving it a clean,
secure single-user default.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Protocol

from headroom.proxy.loopback_guard import is_loopback_host

USER_ID_HEADER = "x-headroom-user-id"


class IdentityResolver(Protocol):
    def __call__(self, request: Any, *, default: str) -> str: ...


_resolver: IdentityResolver | None = None


class UnresolvedPrincipalError(LookupError):
    """An installed identity resolver could not establish a principal."""


def set_identity_resolver(resolver: IdentityResolver | None) -> None:
    """Install (or clear) a custom identity resolver — the enterprise hook."""
    global _resolver
    _resolver = resolver


def resolve_authenticated_principal(request: Any) -> str | None:
    """Return the authenticated principal for ``request``, or ``None``.

    Only a registered custom resolver (see :func:`set_identity_resolver`)
    establishes a real per-caller identity. The OSS default binds every
    network caller to the same proxy-token identity and lets loopback callers
    *choose* a partition by header, so neither is an authenticated principal
    and both return ``None`` here. Callers that must isolate data between
    principals (e.g. the response cache) combine this with the caller's own
    provider credential rather than trusting the default identity.

    An installed resolver that raises, or returns no principal, means the
    principal is unknown rather than absent: this raises so the caller fails
    closed instead of silently sharing data across principals.
    """
    if _resolver is None:
        return None
    principal = _resolver(request, default="")
    if not principal:
        raise UnresolvedPrincipalError("identity resolver returned no principal")
    return principal


def _default_os_user() -> str:
    return os.environ.get("USER", os.environ.get("USERNAME", "default"))


def _client_host(request: Any) -> str | None:
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) if client is not None else None
    return host if isinstance(host, str) else None


def _token_identity() -> str | None:
    token = os.environ.get("HEADROOM_PROXY_TOKEN")
    if not token:
        return None
    return "tok_" + hashlib.sha256(token.encode()).hexdigest()[:16]


def resolve_memory_identity(request: Any, *, default: str | None = None) -> str:
    """Resolve the memory partition id for a request.

    A registered custom resolver wins. Otherwise the header is honored only for
    loopback callers; every other caller is bound to the proxy token (or the OS
    user), so it can never address another user's partition.
    """
    fallback = default if default is not None else _default_os_user()

    if _resolver is not None:
        return _resolver(request, default=fallback)

    header_value: str | None
    try:
        header_value = request.headers.get(USER_ID_HEADER)
    except Exception:
        header_value = None
    if header_value is not None:
        header_value = header_value.strip() or None

    host = _client_host(request)
    # Missing peer metadata is not evidence of loopback. Fail closed so unusual
    # ASGI transports or incomplete request doubles cannot opt into header trust.
    is_local = host is not None and is_loopback_host(host)

    if header_value is not None:
        if is_local:
            return header_value
        # A caller-supplied value cannot authenticate its own authority to select
        # that partition. Remote multi-tenant selection belongs in the custom
        # resolver hook, where it can be bound to authenticated caller context.

    if not is_local:
        token_id = _token_identity()
        if token_id is not None:
            return token_id
    return fallback
