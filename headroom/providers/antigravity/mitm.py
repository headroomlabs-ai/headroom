"""Local TLS-intercepting front for the Antigravity CLI (``agy``).

``agy`` signed in with a Google account (``oauth-personal``) talks to the
Cloud Code Assist API (``*cloudcode-pa.googleapis.com``) and offers no
setting to point that traffic at a custom base URL. It does, however, honor
``HTTPS_PROXY`` and trust an extra CA through ``AGY_CA_CERT`` (its documented
corporate-proxy setup). This module uses exactly that seam:

* ``agy`` is launched with ``HTTPS_PROXY`` pointing at this front and
  ``AGY_CA_CERT`` pointing at a CA bundle that includes a locally generated CA.
* CONNECT tunnels to Cloud Code hosts are terminated with a leaf certificate
  signed by that CA. Model calls (``/v1internal:streamGenerateContent``) are
  forwarded to the local Headroom proxy, which compresses them and sends them
  on to the original host. Every other Cloud Code call goes straight to its
  original host.
* Every other host is tunneled byte-for-byte without decryption, so pinned
  clients (updater, Play services) keep working.

The front fails open: if the Headroom proxy is unreachable the model call is
sent directly upstream, so ``agy`` never breaks because of Headroom.

Only ``agy``'s own process trusts the generated CA (via ``AGY_CA_CERT``); it is
never added to the system trust store. The CA private key stays in the user's
Headroom directory.
"""

from __future__ import annotations

import asyncio
import datetime
import ipaddress
import logging
import os
import ssl
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Cloud Code Assist hosts whose traffic is decrypted. Everything else is tunneled.
_INTERCEPT_SUFFIXES = (
    "cloudcode-pa.googleapis.com",
    "cloudcode-pa.sandbox.googleapis.com",
)
# Paths sent through the Headroom proxy for compression.
_COMPRESS_PATH_PREFIXES = ("/v1internal:streamGenerateContent",)
# Header the Headroom Cloud Code handler reads to keep the original upstream host.
UPSTREAM_HEADER = "x-headroom-cloudcode-upstream"

_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}
_MAX_HEADER_BYTES = 64 * 1024


def is_intercepted_host(host: str) -> bool:
    # Matches cloudcode-pa.googleapis.com and its daily-/autopush-/sandbox variants.
    host = host.lower().rstrip(".")
    return host.endswith(_INTERCEPT_SUFFIXES)


def is_allowed_cloudcode_upstream(url: str) -> bool:
    """True when ``url`` is an https Cloud Code Assist origin (used to validate the override header)."""
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme != "https" or not parts.hostname or parts.path not in ("", "/"):
        return False
    if parts.username or parts.password or parts.query or parts.fragment:
        return False
    return is_intercepted_host(parts.hostname)


def _should_compress(path: str) -> bool:
    return path.startswith(_COMPRESS_PATH_PREFIXES)


# ---------------------------------------------------------------------------
# Certificate authority
# ---------------------------------------------------------------------------


def default_ca_dir() -> Path:
    base = os.environ.get("HEADROOM_HOME")
    root = Path(base) if base else Path.home() / ".headroom"
    return root / "agy-mitm"


@dataclass(frozen=True)
class CertificateAuthority:
    cert_path: Path
    key_path: Path
    bundle_path: Path


def ensure_ca(ca_dir: Path | None = None) -> CertificateAuthority:
    """Create (or reuse) the local CA and a bundle file for ``AGY_CA_CERT``.

    The bundle holds the local CA plus the public roots from ``certifi`` so the
    setting works whether ``agy`` appends to or replaces its root pool.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    ca_dir = ca_dir or default_ca_dir()
    ca_dir.mkdir(parents=True, exist_ok=True)
    cert_path = ca_dir / "ca.pem"
    key_path = ca_dir / "ca-key.pem"
    bundle_path = ca_dir / "agy-ca-bundle.pem"

    now = datetime.datetime.now(datetime.timezone.utc)
    valid = False
    if cert_path.exists() and key_path.exists():
        try:
            existing = x509.load_pem_x509_certificate(cert_path.read_bytes())
            valid = existing.not_valid_after_utc > now + datetime.timedelta(days=7)
        except Exception:  # noqa: BLE001 - regenerate on any parse problem
            valid = False

    if not valid:
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name(
            [
                x509.NameAttribute(NameOID.COMMON_NAME, "Headroom local agy CA"),
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Headroom (local only)"),
            ]
        )
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=825))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=True,
                    crl_sign=True,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False
            )
            .sign(key, hashes.SHA256())
        )
        _write_private(
            key_path,
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ),
        )
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))

    bundle = cert_path.read_bytes()
    try:
        import certifi

        bundle += b"\n" + Path(certifi.where()).read_bytes()
    except Exception:  # noqa: BLE001 - certifi is optional; CA alone still works when agy appends
        pass
    bundle_path.write_bytes(bundle)
    return CertificateAuthority(cert_path=cert_path, key_path=key_path, bundle_path=bundle_path)


def _write_private(path: Path, data: bytes) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)


def _truststore_injected() -> bool:
    """True when ``truststore.inject_into_ssl()`` replaced ``ssl.SSLContext``.

    truststore's context is client-only: it verifies the peer after every
    handshake, so as a TLS server it rejects agy ("Peer sent no certificates
    to verify"). Headroom's CLI injects it, which is why ``headroom wrap agy``
    runs this front in its own process (see :func:`start_front_process`).
    """
    return ssl.SSLContext.__module__.startswith("truststore")


class _LeafFactory:
    """Issues and caches per-host server TLS contexts signed by the local CA."""

    def __init__(self, ca: CertificateAuthority) -> None:
        from cryptography import x509
        from cryptography.hazmat.primitives import serialization

        self._ca_cert = x509.load_pem_x509_certificate(ca.cert_path.read_bytes())
        from cryptography.hazmat.primitives.asymmetric import ec

        key = serialization.load_pem_private_key(ca.key_path.read_bytes(), password=None)
        if not isinstance(key, ec.EllipticCurvePrivateKey):
            raise ValueError(f"unexpected CA key type in {ca.key_path}")
        self._ca_key = key
        self._tmp = tempfile.TemporaryDirectory(prefix="headroom-agy-")
        self._cache: dict[str, ssl.SSLContext] = {}
        self._lock = threading.Lock()

    def context_for(self, host: str) -> ssl.SSLContext:
        with self._lock:
            ctx = self._cache.get(host)
            if ctx is None:
                ctx = self._issue(host)
                self._cache[host] = ctx
            return ctx

    def _issue(self, host: str) -> ssl.SSLContext:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

        key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.datetime.now(datetime.timezone.utc)
        try:
            san: x509.GeneralName = x509.IPAddress(ipaddress.ip_address(host))
        except ValueError:
            san = x509.DNSName(host)
        cert = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)]))
            .issuer_name(self._ca_cert.subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=30))
            .add_extension(x509.SubjectAlternativeName([san]), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(self._ca_key.public_key()),
                critical=False,
            )
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False
            )
            .sign(self._ca_key, hashes.SHA256())
        )
        safe = "".join(c if c.isalnum() or c in ".-" else "_" for c in host)
        path = Path(self._tmp.name) / f"{safe}.pem"
        _write_private(
            path,
            cert.public_bytes(serialization.Encoding.PEM)
            + key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ),
        )
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(str(path))
        ctx.set_alpn_protocols(["http/1.1"])
        return ctx

    def close(self) -> None:
        self._tmp.cleanup()


# ---------------------------------------------------------------------------
# HTTP/1.1 helpers
# ---------------------------------------------------------------------------


class _BadRequest(Exception):
    pass


async def _read_head(reader: asyncio.StreamReader) -> bytes | None:
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except asyncio.IncompleteReadError as e:
        if not e.partial.strip():
            return None
        raise _BadRequest("truncated request head") from e
    except asyncio.LimitOverrunError as e:
        raise _BadRequest("request head too large") from e
    return head


async def _read_body(reader: asyncio.StreamReader, headers: list[tuple[str, str]]) -> bytes:
    lower = {k.lower(): v for k, v in headers}
    if "chunked" in lower.get("transfer-encoding", "").lower():
        chunks = []
        while True:
            size_line = await reader.readuntil(b"\r\n")
            size = int(size_line.split(b";", 1)[0].strip(), 16)
            if size == 0:
                # Trailers (ignored) end with an empty line.
                while (await reader.readuntil(b"\r\n")) != b"\r\n":
                    pass
                break
            chunks.append(await reader.readexactly(size))
            await reader.readexactly(2)
        return b"".join(chunks)
    length = int(lower.get("content-length", "0") or 0)
    return await reader.readexactly(length) if length else b""


def _parse_head(head: bytes) -> tuple[str, str, str, list[tuple[str, str]]]:
    lines = head.decode("latin-1").split("\r\n")
    try:
        method, target, version = lines[0].split(" ", 2)
    except ValueError as e:
        raise _BadRequest(f"bad request line {lines[0]!r}") from e
    headers = []
    for line in lines[1:]:
        if not line:
            continue
        name, sep, value = line.partition(":")
        if not sep:
            raise _BadRequest(f"bad header line {line!r}")
        headers.append((name.strip(), value.strip()))
    return method, target, version, headers


# ---------------------------------------------------------------------------
# Proxy server
# ---------------------------------------------------------------------------


class AgyInterceptProxy:
    """CONNECT proxy that routes agy's Cloud Code model calls through Headroom."""

    def __init__(
        self,
        headroom_url: str,
        ca: CertificateAuthority,
        host: str = "127.0.0.1",
        port: int = 0,
        stats_path: Path | None = None,
    ) -> None:
        if _truststore_injected():
            raise RuntimeError(
                "truststore is injected into ssl in this process; run the agy front "
                "with start_front_process() instead"
            )
        self.stats_path = stats_path
        self.headroom_url = headroom_url.rstrip("/")
        self.ca = ca
        self.host = host
        self.port = port
        self._leaves = _LeafFactory(ca)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.AbstractServer | None = None
        self._client: Any = None  # httpx.AsyncClient, created on the loop
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._start_error: BaseException | None = None
        self.stats = {"compressed_calls": 0, "direct_calls": 0, "tunnels": 0, "fallbacks": 0}

    # -- lifecycle -----------------------------------------------------------

    def start_in_thread(self, timeout: float = 10.0) -> int:
        self._thread = threading.Thread(target=self._run, name="headroom-agy-front", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            raise RuntimeError("agy intercept proxy did not start in time")
        if self._start_error is not None:
            raise RuntimeError(f"agy intercept proxy failed to start: {self._start_error}")
        return self.port

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._start())
        except BaseException as e:  # noqa: BLE001
            self._start_error = e
            self._ready.set()
            return
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            loop.run_until_complete(self._shutdown())
            loop.close()

    async def _start(self) -> None:
        import httpx

        # trust_env=False: never route our own upstream calls through HTTPS_PROXY (ourselves).
        self._client = httpx.AsyncClient(
            http2=False,
            trust_env=False,
            timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=30.0),
            follow_redirects=False,
        )
        self._server = await asyncio.start_server(
            self._handle_client, self.host, self.port, limit=_MAX_HEADER_BYTES
        )
        sock = self._server.sockets[0]
        self.port = sock.getsockname()[1]

    async def _shutdown(self) -> None:
        if self._server is not None:
            self._server.close()
        if self._client is not None:
            await self._client.aclose()
        self._leaves.close()

    def _bump(self, key: str) -> None:
        self.stats[key] += 1
        if self.stats_path is not None:
            try:
                import json

                self.stats_path.write_text(json.dumps(self.stats), encoding="utf-8")
            except OSError:
                pass

    def stop(self) -> None:
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5)

    # -- connection handling -------------------------------------------------

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = await _read_head(reader)
            if head is None:
                return
            method, target, _version, _headers = _parse_head(head)
            if method.upper() != "CONNECT":
                writer.write(
                    b"HTTP/1.1 405 Method Not Allowed\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
                )
                await writer.drain()
                return
            host, _, port_s = target.rpartition(":")
            host = host.strip("[]")
            port = int(port_s) if port_s.isdigit() else 443
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await writer.drain()
            if port == 443 and is_intercepted_host(host):
                await self._intercept(host, reader, writer)
            else:
                await self._tunnel(host, port, reader, writer)
        except (_BadRequest, ConnectionError, asyncio.IncompleteReadError, ssl.SSLError) as e:
            logger.debug("agy front: connection ended: %s", e)
        except Exception:  # noqa: BLE001
            logger.exception("agy front: unexpected error")
        finally:
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass

    async def _tunnel(
        self, host: str, port: int, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._bump("tunnels")
        up_reader, up_writer = await asyncio.open_connection(host, port)

        async def pump(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
            try:
                while data := await src.read(65536):
                    dst.write(data)
                    await dst.drain()
            except (ConnectionError, OSError):
                pass
            finally:
                try:
                    dst.close()
                except Exception:  # noqa: BLE001
                    pass

        await asyncio.gather(pump(reader, up_writer), pump(up_reader, writer))

    async def _intercept(
        self, host: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        await writer.start_tls(self._leaves.context_for(host))
        while True:
            head = await _read_head(reader)
            if head is None:
                return
            method, target, _version, headers = _parse_head(head)
            body = await _read_body(reader, headers)
            keep_alive = await self._forward(host, method, target, headers, body, writer)
            if not keep_alive:
                return

    async def _forward(
        self,
        host: str,
        method: str,
        target: str,
        headers: list[tuple[str, str]],
        body: bytes,
        writer: asyncio.StreamWriter,
    ) -> bool:
        import httpx

        assert self._client is not None
        out_headers = [(k, v) for k, v in headers if k.lower() not in _HOP_BY_HOP]
        # httpx would otherwise add its own Accept-Encoding and we relay raw bytes,
        # so a client that did not ask for compression must get identity.
        if not any(k.lower() == "accept-encoding" for k, _ in out_headers):
            out_headers.append(("Accept-Encoding", "identity"))
        client_close = any(k.lower() == "connection" and "close" in v.lower() for k, v in headers)
        origin = f"https://{host}"

        response = None
        if _should_compress(target):
            req = self._client.build_request(
                method,
                f"{self.headroom_url}{target}",
                headers=[*out_headers, (UPSTREAM_HEADER, origin)],
                content=body,
            )
            try:
                response = await self._client.send(req, stream=True)
                self._bump("compressed_calls")
            except httpx.TransportError as e:
                logger.warning(
                    "agy front: Headroom proxy unreachable (%s); sending directly upstream", e
                )
                self._bump("fallbacks")
                response = None
        if response is None:
            req = self._client.build_request(
                method, f"{origin}{target}", headers=out_headers, content=body
            )
            response = await self._client.send(req, stream=True)
            self._bump("direct_calls")

        try:
            reason = response.reason_phrase or ""
            lines = [f"HTTP/1.1 {response.status_code} {reason}".rstrip()]
            for k, v in response.headers.multi_items():
                if k.lower() in _HOP_BY_HOP:
                    continue
                lines.append(f"{k}: {v}")
            lines.append("Transfer-Encoding: chunked")
            if client_close:
                lines.append("Connection: close")
            writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
            async for chunk in response.aiter_raw():
                if chunk:
                    writer.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    await writer.drain()
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        finally:
            await response.aclose()
        return not client_close


# ---------------------------------------------------------------------------
# Out-of-process launch (used by `headroom wrap agy`)
# ---------------------------------------------------------------------------

_READY_PREFIX = "HEADROOM_AGY_FRONT_PORT="


@dataclass
class FrontProcess:
    process: subprocess.Popen[str]
    port: int
    stats_path: Path
    log_path: Path

    def read_stats(self) -> dict[str, int]:
        import json

        try:
            data = json.loads(self.stats_path.read_text(encoding="utf-8"))
            return {str(k): int(v) for k, v in data.items()}
        except (OSError, ValueError, AttributeError, TypeError):
            return {"compressed_calls": 0, "direct_calls": 0, "tunnels": 0, "fallbacks": 0}

    def stop(self) -> None:
        if self.process.poll() is None:
            try:
                if self.process.stdin:
                    self.process.stdin.close()  # front exits on stdin EOF
                self.process.wait(timeout=3)
            except Exception:  # noqa: BLE001
                self.process.kill()


def start_front_process(
    headroom_url: str,
    ca_dir: Path,
    log_path: Path,
    *,
    verbose: bool = False,
    timeout: float = 20.0,
) -> FrontProcess:
    """Run the front in a child Python process and wait for its port.

    A separate process keeps it out of the CLI's truststore-injected ``ssl``
    module, and a crash there cannot take the wrapper down. The child exits when
    its stdin closes, so it never outlives the wrapper. It gets its own process
    group so Ctrl+C in agy's console does not kill it mid-session.
    """
    import sys

    stats_path = log_path.with_suffix(".stats.json")
    try:
        stats_path.unlink()
    except OSError:
        pass
    cmd = [
        sys.executable,
        "-m",
        "headroom.providers.antigravity.mitm",
        "--headroom-url",
        headroom_url,
        "--ca-dir",
        str(ca_dir),
        "--log-file",
        str(log_path),
        "--stats-file",
        str(stats_path),
    ]
    if verbose:
        cmd.append("--verbose")
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    env = dict(os.environ)
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(key, None)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
        **kwargs,
    )
    result: dict[str, int] = {}

    def _wait_ready() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith(_READY_PREFIX):
                result["port"] = int(line[len(_READY_PREFIX) :].strip())
                return

    reader = threading.Thread(target=_wait_ready, daemon=True)
    reader.start()
    reader.join(timeout)
    if "port" not in result:
        proc.kill()
        raise RuntimeError(f"agy front did not start; see {log_path}")
    return FrontProcess(process=proc, port=result["port"], stats_path=stats_path, log_path=log_path)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Headroom intercept front for the agy CLI")
    parser.add_argument("--headroom-url", required=True)
    parser.add_argument("--ca-dir", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--stats-file", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    handler: logging.Handler
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(args.log_file, encoding="utf-8")
    else:
        handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)

    front = AgyInterceptProxy(
        headroom_url=args.headroom_url,
        ca=ensure_ca(args.ca_dir),
        host=args.host,
        port=args.port,
        stats_path=args.stats_file,
    )
    port = front.start_in_thread()
    logger.info("agy front listening on %s:%s -> %s", args.host, port, args.headroom_url)
    print(f"{_READY_PREFIX}{port}", flush=True)
    try:
        # Block until the parent closes our stdin (or dies).
        while sys.stdin.read(4096):
            pass
    except (KeyboardInterrupt, OSError):
        pass
    logger.info("agy front stopping; stats=%s", front.stats)
    front.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
