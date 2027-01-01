"""Explain upstream TLS failures in words a user (and their IT team) can act on.

Behind a corporate TLS-inspection gateway every certificate Headroom sees is
re-signed by the company's root. When that root is not trusted, the only thing
that reaches the user today is ``CERTIFICATE_VERIFY_FAILED`` wrapped in a 502.
This module turns that into: *who* signed the certificate (e.g. "Zscaler
Intermediate Root CA"), what that means, and the exact fix.

It is used in two places:

* the proxy's upstream error paths, so the agent's error line names the cause
  (:func:`describe_upstream_failure`), and
* ``headroom doctor --network`` (:func:`probe_endpoint`).

To learn the issuer, the probe performs a second, *unverified* TLS handshake
purely to read the presented certificate. Nothing is sent over that
connection: it is closed straight after the handshake.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import socket
import ssl
import tempfile
import threading
import time
import urllib.request
from collections.abc import Mapping, MutableMapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

from headroom.offline import OfflineEgressBlocked, guard_egress, note_refusal

logger = logging.getLogger("headroom.proxy")

DOCS_URL = "https://docs.headroomlabs.ai/docs/corporate-networks"

# Issuer substrings (lower-cased) of common TLS-inspection products. Matching is
# on the issuer's organization / common name, so a customer-uploaded
# intermediate ("Acme Corp Zscaler SubCA") still resolves to the product.
_INSPECTION_VENDORS: tuple[tuple[str, str], ...] = (
    ("zscaler", "Zscaler"),
    ("netskope", "Netskope"),
    ("palo alto", "Palo Alto Networks"),
    ("globalprotect", "Palo Alto Networks"),
    ("prisma", "Palo Alto Networks"),
    ("cisco umbrella", "Cisco Umbrella"),
    ("cisco secure access", "Cisco Secure Access"),
    ("fortinet", "Fortinet"),
    ("fortigate", "Fortinet"),
    ("forcepoint", "Forcepoint"),
    ("websense", "Forcepoint"),
    ("blue coat", "Symantec / Broadcom"),
    ("bluecoat", "Symantec / Broadcom"),
    ("symantec", "Symantec / Broadcom"),
    ("cloudflare gateway", "Cloudflare Gateway"),
    ("cloudflare for teams", "Cloudflare Gateway"),
    ("iboss", "iboss"),
    ("check point", "Check Point"),
    ("checkpoint", "Check Point"),
    ("sophos", "Sophos"),
    ("skyhigh", "Skyhigh Security"),
    ("mcafee web gateway", "Skyhigh Security"),
    ("menlo security", "Menlo Security"),
    ("barracuda", "Barracuda"),
)

# ``_ssl.Certificate.public_bytes`` format flag (Python 3.13+ chain API).
_ENCODING_DER = getattr(ssl._ssl, "ENCODING_DER", 1)  # type: ignore[attr-defined]

_PROBE_TIMEOUT_S = 4.0
_PROBE_CACHE_TTL_S = 300.0
_probe_cache: dict[tuple[str, int, bool], tuple[float, ChainInfo]] = {}
_probe_lock = threading.Lock()
# One in-flight probe per (host, port): a burst of failing requests waits for
# the first handshake instead of each opening its own.
_probe_inflight: dict[tuple[str, int, bool], threading.Lock] = {}
_logged_hosts: set[str] = set()


@dataclass
class ChainInfo:
    """What the network presented for ``host`` — no trust decision implied."""

    host: str
    port: int
    reachable: bool
    issuer: str | None = None
    subject: str | None = None
    inspection_vendor: str | None = None
    via_proxy: str | None = None
    error: str | None = None
    chain_issuers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Exception inspection
# ---------------------------------------------------------------------------


def find_cert_verify_error(exc: BaseException | None) -> ssl.SSLCertVerificationError | None:
    """Return the certificate-verification error buried in ``exc``'s chain.

    httpx wraps httpcore, which wraps the ``ssl`` error, and websockets
    re-raises it directly; walk ``__cause__``/``__context__`` (bounded) and the
    exception args to find it.
    """
    seen: set[int] = set()
    stack: list[BaseException] = [exc] if exc is not None else []
    while stack:
        cur = stack.pop()
        if id(cur) in seen or len(seen) > 32:
            continue
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLCertVerificationError):
            return cur
        for nxt in (cur.__cause__, cur.__context__):
            if isinstance(nxt, BaseException):
                stack.append(nxt)
        for arg in getattr(cur, "args", ()):
            if isinstance(arg, BaseException):
                stack.append(arg)
    return None


def _looks_like_cert_failure(exc: BaseException) -> bool:
    # Some stacks (httpcore on certain paths) stringify the ssl error into a
    # plain ConnectError without chaining it.
    text = str(exc)
    return "CERTIFICATE_VERIFY_FAILED" in text or "certificate verify failed" in text


# ---------------------------------------------------------------------------
# Presented-chain probe
# ---------------------------------------------------------------------------


def identify_inspection_vendor(*names: str | None) -> str | None:
    """Map certificate issuer / subject strings to a TLS-inspection product."""
    for name in names:
        if not name:
            continue
        lowered = name.lower()
        for needle, vendor in _INSPECTION_VENDORS:
            if needle in lowered:
                return vendor
    return None


def _name_to_str(name: Any) -> str | None:
    """Render a decoded ``getpeercert()``-style name tuple as ``O=..., CN=...``."""
    if not name:
        return None
    parts: list[str] = []
    wanted = {"organizationName": "O", "organizationalUnitName": "OU", "commonName": "CN"}
    for rdn in name:
        for key, value in rdn:
            if key in wanted:
                parts.append(f"{wanted[key]}={value}")
    return ", ".join(parts) or None


def _decode_der(der: bytes) -> dict[str, Any]:
    """Decode a DER certificate into ``getpeercert()`` form without verifying it.

    Uses ``cryptography`` when installed, else CPython's own decoder (the one
    ``ssl`` uses internally), which needs a PEM file on disk.
    """
    try:
        from cryptography import x509
        from cryptography.x509.oid import NameOID

        cert = x509.load_der_x509_certificate(der)

        def _rdns(n: Any) -> tuple[tuple[tuple[str, str], ...], ...]:
            mapping = {
                NameOID.ORGANIZATION_NAME: "organizationName",
                NameOID.ORGANIZATIONAL_UNIT_NAME: "organizationalUnitName",
                NameOID.COMMON_NAME: "commonName",
            }
            return tuple(((mapping[a.oid], str(a.value)),) for a in n if a.oid in mapping)

        return {"issuer": _rdns(cert.issuer), "subject": _rdns(cert.subject)}
    except Exception:
        pass
    pem = ssl.DER_cert_to_PEM_cert(der)
    fd, path = tempfile.mkstemp(suffix=".pem")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(pem)
        decoded: dict[str, Any] = ssl._ssl._test_decode_cert(path)  # type: ignore[attr-defined]
        return decoded
    except Exception:
        return {}
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _proxy_for(host: str) -> str | None:
    """The HTTPS proxy the upstream client would use for ``host``, if any.

    Environment only, like httpx's ``trust_env``: the OS proxy settings that
    ``urllib.request.getproxies`` also reads on macOS/Windows are not what the
    proxy's requests use, so probing through them would diagnose another path.
    """
    try:
        if urllib.request.proxy_bypass_environment(host):  # type: ignore[attr-defined]
            return None
        env = urllib.request.getproxies_environment()
    except Exception:
        return None
    return env.get("https") or env.get("all") or None


def _open_tunnel(host: str, port: int, proxy_url: str, timeout: float) -> socket.socket:
    """Open a TCP connection to ``host:port`` through an HTTP CONNECT proxy."""
    parts = urlsplit(proxy_url if "://" in proxy_url else f"http://{proxy_url}")
    if parts.scheme not in ("http", ""):
        raise OSError(f"unsupported proxy scheme {parts.scheme!r} for the TLS probe")
    sock = socket.create_connection((parts.hostname or "", parts.port or 8080), timeout=timeout)
    request = f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n"
    if parts.username:
        token = base64.b64encode(f"{parts.username}:{parts.password or ''}".encode()).decode()
        request += f"Proxy-Authorization: Basic {token}\r\n"
    sock.sendall((request + "\r\n").encode())
    reply = b""
    while b"\r\n\r\n" not in reply and len(reply) < 8192:
        chunk = sock.recv(1024)
        if not chunk:
            break
        reply += chunk
    status_line = reply.split(b"\r\n", 1)[0].decode("latin-1", "replace")
    if " 200" not in status_line:
        sock.close()
        raise OSError(f"proxy refused CONNECT: {status_line or 'no reply'}")
    return sock


def _public_address(host: str, port: int, timeout: float) -> tuple[str, int] | None:
    """Resolve ``host`` once and return a public address, or None if it is not public.

    The request-path probe can be pointed at a per-request upstream, so it must
    not become a way to read the certificate of an internal service. Returning
    the checked address (instead of re-resolving) keeps DNS rebinding out too.
    """
    import ipaddress

    # No timeout knob exists for getaddrinfo; the caller already runs off the
    # event loop, and the process-wide socket default must not be touched here.
    del timeout
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    for _family, _type, _proto, _canon, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if not ip.is_global:
            return None
    return (str(infos[0][4][0]), port) if infos else None


def probe_presented_chain(
    host: str,
    port: int = 443,
    *,
    timeout: float = _PROBE_TIMEOUT_S,
    use_cache: bool = True,
    allow_private: bool = False,
) -> ChainInfo:
    """Handshake with ``host`` *without verification* and report who signed it.

    Goes through the same explicit HTTPS proxy the environment configures, so an
    explicit-proxy deployment sees the same re-signed chain the proxy would.
    Results are cached for a few minutes so a burst of failing requests costs a
    single probe. Hosts resolving to private, loopback or link-local addresses
    are skipped unless ``allow_private`` (``doctor``, which the user runs on
    purpose, sets it).
    """
    # allow_private is part of the key so a doctor/test probe of a private host
    # can never be served to the request path.
    key = (host, port, allow_private)
    if not use_cache:
        return _probe_uncached(host, port, timeout=timeout, allow_private=allow_private)
    with _probe_lock:
        gate = _probe_inflight.setdefault(key, threading.Lock())
    with gate:
        with _probe_lock:
            cached = _probe_cache.get(key)
        if cached and time.monotonic() - cached[0] < _PROBE_CACHE_TTL_S:
            return cached[1]
        info = _probe_uncached(host, port, timeout=timeout, allow_private=allow_private)
        with _probe_lock:
            _probe_cache[key] = (time.monotonic(), info)
        return info


def _probe_uncached(host: str, port: int, *, timeout: float, allow_private: bool) -> ChainInfo:
    proxy = _proxy_for(host)
    info = ChainInfo(host=host, port=port, reachable=False, via_proxy=proxy)
    # A second connection Headroom opens on its own, so HEADROOM_OFFLINE refuses
    # it. It only enriches a diagnostic: on the request path the refusal becomes
    # "no chain to report", and the TLS explanation is still given without it.
    try:
        guard_egress("TLS certificate-chain probe", f"{host}:{port}")
    except OfflineEgressBlocked as blocked:
        info.error = f"skipped: {note_refusal(blocked, logger)}"
        return info
    # Certificate-inspection handshake only: it reads the presented chain and
    # closes without sending a byte, so it deliberately skips verification (the
    # chain is what we are diagnosing). It still refuses TLS < 1.2, and it only
    # connects through the public-address / env-proxy CONNECT guard below.
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        if proxy:
            raw = _open_tunnel(host, port, proxy, timeout)
        else:
            target = (host, port) if allow_private else _public_address(host, port, timeout)
            if target is None:
                info.error = "skipped: host resolves to a non-public address"
                return info
            raw = socket.create_connection(target, timeout=timeout)
        with ctx.wrap_socket(raw, server_hostname=host) as tls:
            info.reachable = True
            ders: list[bytes] = []
            get_chain = getattr(tls, "get_unverified_chain", None)  # Python 3.13+
            if get_chain is not None:
                try:
                    ders = [
                        c if isinstance(c, bytes) else c.public_bytes(_ENCODING_DER)
                        for c in get_chain() or []
                    ]
                except Exception:
                    ders = []
            if not ders:
                leaf = tls.getpeercert(binary_form=True)
                ders = [leaf] if leaf else []
        decoded = [_decode_der(d) for d in ders]
        if decoded:
            info.subject = _name_to_str(decoded[0].get("subject"))
            info.issuer = _name_to_str(decoded[0].get("issuer"))
            info.chain_issuers = [s for d in decoded if (s := _name_to_str(d.get("issuer")))]
        info.inspection_vendor = identify_inspection_vendor(info.issuer, *info.chain_issuers)
    except Exception as exc:
        info.error = f"{type(exc).__name__}: {exc}"
    return info


# ---------------------------------------------------------------------------
# User-facing explanation
# ---------------------------------------------------------------------------


def _fix_lines(vendor: str | None) -> list[str]:
    who = f"{vendor} " if vendor else "your network's "
    return [
        f"Headroom trusts the operating system's certificate store, where IT normally "
        f"installs the {who}root certificate. If your browser and Claude Code work but "
        f"Headroom does not, that root is not in this machine's store.",
        "Fix (pick one): ask IT to install the root in the OS certificate store; or export "
        "it to a PEM file and set HEADROOM_CA_BUNDLE=/path/to/root.pem (NODE_EXTRA_CA_CERTS "
        "also works); or ask IT to exempt the provider domains from TLS inspection.",
        "Run `headroom doctor --network` for a full report.",
    ]


def explain_cert_failure(host: str, verify_message: str | None, info: ChainInfo | None) -> str:
    """One paragraph a user can act on (and forward to IT)."""
    reason = verify_message or "certificate verify failed"
    head = f"Headroom could not verify the TLS certificate for {host} ({reason})."
    if info is not None and info.issuer:
        if info.inspection_vendor:
            head += (
                f" The certificate was issued by '{info.issuer}': {info.inspection_vendor} "
                f"is inspecting this connection."
            )
        else:
            head += f" The certificate was issued by '{info.issuer}'."
    return " ".join([head, *_fix_lines(info.inspection_vendor if info else None), DOCS_URL])


def describe_upstream_failure(
    exc: BaseException, url: str | None, *, probe: bool = True, allow_private: bool = False
) -> str | None:
    """Actionable message for a certificate-verification failure, else ``None``.

    ``None`` means "not a TLS trust problem" and the caller keeps its existing
    message. Safe to call from a request's error path: the probe is bounded by a
    short timeout and cached per host. Blocking — async callers should use
    :func:`describe_upstream_failure_async`.
    """
    cert_err = find_cert_verify_error(exc)
    if cert_err is None and not _looks_like_cert_failure(exc):
        return None
    parts = urlsplit(url or "")
    host = parts.hostname or "the upstream API"
    port = parts.port or (443 if parts.scheme in ("https", "wss", "") else 80)
    info = (
        probe_presented_chain(host, port, allow_private=allow_private)
        if probe and parts.hostname
        else None
    )
    verify_message = getattr(cert_err, "verify_message", None) if cert_err else None
    message = explain_cert_failure(host, verify_message, info)
    if host not in _logged_hosts:
        _logged_hosts.add(host)
        logger.error("event=upstream_tls_untrusted host=%s detail=%s", host, message)
    return message


async def describe_upstream_failure_async(
    exc: BaseException, url: str | None, *, probe: bool = True
) -> str | None:
    """:func:`describe_upstream_failure` off the event loop."""
    import asyncio

    if find_cert_verify_error(exc) is None and not _looks_like_cert_failure(exc):
        return None
    return await asyncio.to_thread(describe_upstream_failure, exc, url, probe=probe)


# ---------------------------------------------------------------------------
# Endpoint check for `headroom doctor --network`
# ---------------------------------------------------------------------------


@dataclass
class EndpointReport:
    """Result of checking one endpoint Headroom needs."""

    name: str
    url: str
    ok: bool
    chain: ChainInfo
    verified_with: str | None = None
    error: str | None = None
    status: int | None = None
    block_page: bool = False
    elapsed_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["chain"] = self.chain.to_dict()
        return d


def _looks_like_block_page(status: int, content_type: str, body: bytes) -> bool:
    """A TLS-inspection gateway's interstitial rather than the real API."""
    if "text/html" not in content_type.lower():
        return False
    text = body[:8192].decode("utf-8", "replace").lower()
    if identify_inspection_vendor(text) is not None:
        return True
    return status in (403, 407, 451) and ("access denied" in text or "blocked" in text)


def probe_endpoint(name: str, url: str, *, timeout: float = 8.0) -> EndpointReport:
    """Check ``url`` end to end with Headroom's real trust policy.

    Reports the presented chain (and any inspection vendor), whether the chain
    verifies under the policy Headroom will use, and whether the response is a
    gateway block page instead of the service.

    Raises :class:`OfflineEgressBlocked` under ``HEADROOM_OFFLINE`` before
    either connection is attempted; ``headroom doctor`` reports that as a
    skipped check.
    """
    guard_egress("doctor --network endpoint check", url)

    import httpx

    from headroom.proxy.ssl_context import build_httpx_verify

    parts = urlsplit(url)
    chain = probe_presented_chain(
        parts.hostname or "", parts.port or 443, use_cache=False, allow_private=True
    )
    started = time.monotonic()
    try:
        with httpx.Client(verify=build_httpx_verify(), timeout=timeout) as client:
            resp = client.get(url, headers={"User-Agent": "headroom-doctor"})
        elapsed = (time.monotonic() - started) * 1000
        block = _looks_like_block_page(
            resp.status_code, resp.headers.get("content-type", ""), resp.content
        )
        return EndpointReport(
            name=name,
            url=url,
            ok=not block,
            chain=chain,
            verified_with="headroom trust policy",
            status=resp.status_code,
            block_page=block,
            elapsed_ms=round(elapsed, 1),
            error="gateway returned a block/warning page instead of the service" if block else None,
        )
    except Exception as exc:
        cert_err = find_cert_verify_error(exc)
        if cert_err is not None or _looks_like_cert_failure(exc):
            error = explain_cert_failure(
                parts.hostname or url, getattr(cert_err, "verify_message", None), chain
            )
        else:
            error = f"{type(exc).__name__}: {exc}"
        return EndpointReport(name=name, url=url, ok=False, chain=chain, error=error)


def loopback_no_proxy_gap(environ: Mapping[str, str]) -> str | None:
    """Name the proxy var that would capture loopback traffic, if NO_PROXY misses it.

    With ``HTTP(S)_PROXY`` set and no loopback entry in ``NO_PROXY``, an agent's
    requests to ``http://127.0.0.1:8787`` can be sent to the corporate proxy,
    which cannot reach this laptop.
    """
    proxy_var = next(
        (
            v
            for v in (
                "HTTP_PROXY",
                "http_proxy",
                "HTTPS_PROXY",
                "https_proxy",
                "ALL_PROXY",
                "all_proxy",
            )
            if environ.get(v)
        ),
        None,
    )
    if proxy_var is None:
        return None
    no_proxy = ",".join(environ.get(v, "") for v in ("NO_PROXY", "no_proxy")).lower()
    entries = {e.strip() for e in no_proxy.split(",") if e.strip()}
    if "*" in entries or {"127.0.0.1", "localhost"} <= entries:
        return None
    return proxy_var


_BRACKETED_IPV6_ENTRY = re.compile(r"^\[(?P<addr>[^\]]*:[^\]]*)\](?::(?P<port>\d+))?$")


def _effective_no_proxy_var(environ: Mapping[str, str]) -> str | None:
    """The ``NO_PROXY`` variable Python proxy discovery actually reads.

    Mirrors urllib's two passes in ``getproxies_environment`` (which
    httpx also uses): first any case variant in environment order,
    skipping empty values, then only names ending in lowercase
    ``_proxy``, where an empty value clears the earlier result. So
    ``No_proxy=localhost`` after ``NO_PROXY=[::1]`` makes localhost
    effective, while an empty ``NO_PROXY`` does not shadow
    ``No_Proxy=[::1]``. A shadowed value must not drive routing.
    """
    variants = [name for name in environ if name.lower() == "no_proxy"]
    effective: str | None = None
    for name in variants:
        if environ[name]:
            effective = name
    for name in variants:
        if name[-6:] == "_proxy":
            effective = name if environ[name] else None
    return effective


def sanitize_no_proxy_env(environ: MutableMapping[str, str]) -> list[str]:
    """Strip brackets from IPv6 entries in ``NO_PROXY`` in place.

    Container/VM environments commonly export ``NO_PROXY=...,::1,[::1]``.
    httpx (``trust_env``) cannot parse the bracketed form and raises
    ``InvalidURL: Invalid port: ':1]'`` while building its client, which
    killed proxy startup with an error that never mentions NO_PROXY
    (#5404). The unbracketed form parses fine. A port-specific
    ``[addr]:port`` entry is rewritten to ``all://[addr]:port``, the
    spelling httpx accepts, so other ports on that host still use the
    proxy. Only the effective value is rewritten (see
    :func:`_effective_no_proxy_var` for urllib's two-pass selection);
    a shadowed value must not drive routing, and the effective
    variable keeps its original spelling.
    Returns the variables rewritten; an environment with no bracketed
    entries in its effective value is left byte-for-byte alone.
    """
    written: list[str] = []
    effective = _effective_no_proxy_var(environ)
    for var in [effective] if effective is not None else []:
        raw = environ.get(var)
        if not raw or "[" not in raw:
            continue
        entries: list[str] = []
        changed = False
        for entry in raw.split(","):
            stripped = entry.strip()
            match = _BRACKETED_IPV6_ENTRY.match(stripped)
            if match:
                port = match.group("port")
                stripped = f"all://[{match.group('addr')}]:{port}" if port else match.group("addr")
                changed = True
            if stripped and stripped not in entries:
                entries.append(stripped)
        if changed:
            environ[var] = ",".join(entries)
            written.append(var)
    return written


def bracketed_ipv6_no_proxy_exclusions(
    environ: Mapping[str, str],
) -> tuple[tuple[str, int | None], ...]:
    """Bracketed IPv6 ``NO_PROXY`` entries as ``(address, port|None)``.

    Only the effective value counts (urllib's two-pass selection, see
    :func:`_effective_no_proxy_var`). Entries keep their configured
    port (``None`` means every port); routing applies them client-locally (see
    :func:`build_no_proxy_ipv6_async_client`) so the process-wide
    environment stays exactly as the operator wrote it.
    """
    exclusions: list[tuple[str, int | None]] = []
    effective = _effective_no_proxy_var(environ)
    for var in [effective] if effective is not None else []:
        for entry in environ.get(var, "").split(","):
            match = _BRACKETED_IPV6_ENTRY.match(entry.strip())
            if match:
                port = match.group("port")
                item = (match.group("addr").lower(), int(port) if port else None)
                if item not in exclusions:
                    exclusions.append(item)
    return tuple(exclusions)


def _snapshot_proxies(environ: Mapping[str, str]) -> dict[str, str]:
    """``urllib.request.getproxies_environment`` over a private snapshot.

    Same two passes (any case variant first, then names ending in
    lowercase ``_proxy``, where an empty value clears), plus the CGI
    ``HTTP_PROXY`` guard, but reading only ``environ`` -- never the
    process environment.
    """
    proxies: dict[str, str] = {}
    environment: list[tuple[str, str, str]] = []
    for name, value in environ.items():
        if len(name) > 5 and name[-6] == "_" and name[-5:].lower() == "proxy":
            proxy_name = name[:-6].lower()
            environment.append((name, value, proxy_name))
            if value:
                proxies[proxy_name] = value
    if "REQUEST_METHOD" in environ:
        proxies.pop("http", None)
    for name, value, proxy_name in environment:
        if name[-6:] == "_proxy":
            if value:
                proxies[proxy_name] = value
            else:
                proxies.pop(proxy_name, None)
    return proxies


def _snapshot_proxy_mounts(
    environ: Mapping[str, str], httpx: Any, kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    """Proxy mounts httpx would build from the environment, from a snapshot.

    Mirrors ``httpx._utils.get_environment_proxies`` (scheme proxies,
    then ``NO_PROXY`` bypass mounts, ``*`` disabling proxies entirely)
    but over a private, sanitized copy of ``environ``: the process
    environment is never rewritten, not even during construction, so
    other threads keep seeing the operator's original entries (a
    temporary rewrite made ``urllib.request.proxy_bypass`` return
    False for an excluded destination while a watchdog rebuild was
    constructing its client). Bypass entries that are not bracketed
    IPv6 keep httpx's own mount spellings; bracketed entries are
    sanitized in the copy only, and the client subclass applies them
    with effective-port matching.
    """
    import ipaddress

    snapshot = dict(environ)
    sanitize_no_proxy_env(snapshot)
    proxy_info = _snapshot_proxies(snapshot)
    proxy_urls: dict[str, str | None] = {}
    for scheme in ("http", "https", "all"):
        if proxy_info.get(scheme):
            hostname = proxy_info[scheme]
            proxy_urls[f"{scheme}://"] = hostname if "://" in hostname else f"http://{hostname}"
    for hostname in (h.strip() for h in proxy_info.get("no", "").split(",")):
        if hostname == "*":
            return {}
        if not hostname:
            continue
        if "://" in hostname:
            proxy_urls[hostname] = None
            continue
        version: int
        try:
            version = ipaddress.ip_address(hostname).version
        except ValueError:
            version = 0
        if version == 6:
            proxy_urls[f"all://[{hostname}]"] = None
        elif version == 4 or hostname.lower() == "localhost":
            proxy_urls[f"all://{hostname}"] = None
        else:
            proxy_urls[f"all://*{hostname}"] = None
    transport_kwargs = {
        key: kwargs[key] for key in ("verify", "cert", "http1", "http2", "limits") if key in kwargs
    }
    return {
        pattern: (
            None
            if url is None
            else httpx.AsyncHTTPTransport(
                proxy=httpx.Proxy(url), trust_env=False, **transport_kwargs
            )
        )
        for pattern, url in proxy_urls.items()
    }


_DEFAULT_PORTS = {"http": 80, "https": 443, "ws": 80, "wss": 443}
_no_proxy_ipv6_client_cls: Any = None


def build_no_proxy_ipv6_async_client(environ: MutableMapping[str, str], **kwargs: Any) -> Any:
    """Build the upstream ``httpx.AsyncClient``, honouring bracketed IPv6
    ``NO_PROXY`` entries without rewriting the process environment.

    With no bracketed entries this is a plain ``httpx.AsyncClient``.
    Otherwise routing is built from a private snapshot of the
    environment (httpx cannot parse ``[::1]`` and would kill startup,
    #5404): proxy mounts are derived from the sanitized copy and
    passed explicitly with ``trust_env=False``, so httpx never reads
    -- and this factory never rewrites -- the process environment,
    not even during construction. Other threads therefore keep
    seeing the operator's original entries throughout a watchdog
    rebuild. A client subclass then applies the bracketed exclusions
    itself, matching the request's *effective* port. That covers
    what httpx's own mounts cannot: an explicit default port
    (``[fd00::1]:443``) never matches a request URL whose default
    port httpx drops, and httpx 0.25 prefixes scheme-qualified
    entries with ``all://*``, so the rewritten entry matches nothing.
    Non-matching ports fall through to the snapshot mounts, so they
    keep using the proxy. An explicitly configured proxy takes
    precedence: the exclusions are not applied around a proxy the
    operator configured directly, e.g. via ``--http-proxy``.
    Explicit mounts keep their precedence over the snapshot mounts.
    """
    import httpx

    if "proxy" in kwargs and "proxies" not in kwargs:
        # httpx < 0.26 names the explicit-proxy argument ``proxies``.
        import inspect

        if "proxy" not in inspect.signature(httpx.AsyncClient.__init__).parameters:
            kwargs["proxies"] = kwargs.pop("proxy")
    if kwargs.get("proxy", kwargs.get("proxies")) is not None or kwargs.get("trust_env") is False:
        # httpx does not read the environment for proxies in either
        # case, so the bracketed entries cannot crash construction.
        return httpx.AsyncClient(**kwargs)
    exclusions = bracketed_ipv6_no_proxy_exclusions(environ)
    if not exclusions:
        # httpx parses the effective value fine without bracketed
        # entries, explicit mounts included.
        return httpx.AsyncClient(**kwargs)

    # Snapshot path: derive routing privately and stop httpx reading
    # the process environment at all. Preserve httpx's trust_env SSL
    # behaviour from the same snapshot when verify was left default.
    if kwargs.get("verify", True) is True:
        if environ.get("SSL_CERT_FILE"):
            kwargs["verify"] = ssl.create_default_context(cafile=environ["SSL_CERT_FILE"])
        elif environ.get("SSL_CERT_DIR"):
            kwargs["verify"] = ssl.create_default_context(capath=environ["SSL_CERT_DIR"])
    if kwargs.get("transport") is None:
        mounts = _snapshot_proxy_mounts(environ, httpx, kwargs)
        if kwargs.get("mounts") is not None:
            mounts.update(kwargs["mounts"])
        kwargs["mounts"] = mounts
        kwargs["trust_env"] = False
    # With an explicit transport httpx already ignores environment
    # proxies, so only the subclass exclusions are added.

    global _no_proxy_ipv6_client_cls
    if _no_proxy_ipv6_client_cls is None:

        class _NoProxyIPv6AsyncClient(httpx.AsyncClient):
            _no_proxy_ipv6_exclusions: tuple[tuple[str, int | None], ...] = ()

            def _transport_for_url(self, url: Any) -> Any:
                host = url.host.lower()
                effective_port = url.port or _DEFAULT_PORTS.get(url.scheme)
                for addr, port in self._no_proxy_ipv6_exclusions:
                    if addr == host and (port is None or port == effective_port):
                        return self._transport
                return super()._transport_for_url(url)

        _no_proxy_ipv6_client_cls = _NoProxyIPv6AsyncClient

    client = _no_proxy_ipv6_client_cls(**kwargs)
    client._no_proxy_ipv6_exclusions = exclusions
    return client
