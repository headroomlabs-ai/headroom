"""Owner-scoped retrieval for a trusted gateway using the compression sidecar."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from headroom.ccr_files import FILE_HINT_PREFIX, FileRetrieval, _positive_int
from headroom.paths import persistence_allowed, workspace_dir

_owner: ContextVar[str | None] = ContextVar("ccr_gateway_owner", default=None)
_HANDLE = re.compile(r"[a-f0-9]{64}\.(?:json|txt)")
# Any hash-keyed retrieval reference a compressor can emit: `<<ccr:HASH...>>`,
# "Retrieve more|original|full diff: hash=", "[diff_noise CCR: hash=",
# "[N lines compressed. hash=". Deliberately broad: none of them is
# retrievable over HTTP; only the gateway URL the renderer writes is.
_LEGACY_REFERENCE = re.compile(r"(?:<<ccr:|\bhash=)([a-fA-F0-9]{12,64})(?![a-fA-F0-9])")


def legacy_references(value: Any) -> set[str]:
    """The hash-keyed retrieval references in a message tree, lowercased."""
    found: set[str] = set()
    if isinstance(value, str):
        found.update(m.group(0).lower() for m in _LEGACY_REFERENCE.finditer(value))
    elif isinstance(value, dict):
        for child in value.values():
            found |= legacy_references(child)
    elif isinstance(value, list):
        for child in value:
            found |= legacy_references(child)
    return found


def request_owner(request: Any) -> str | None:
    """Only the authenticated gateway can assert the user. Reject joined headers."""
    values = request.headers.getlist("x-headroom-user-id")
    # Accept opaque visible ASCII identifiers (including Auth0's pipe), but
    # reject commas because intermediaries can join duplicate headers.
    if len(values) != 1 or "," in values[0] or not re.fullmatch(r"[!-~]{1,256}", values[0]):
        return None
    return hashlib.sha256(values[0].encode()).hexdigest()


def session_key(session_id: str) -> str:
    owner = _owner.get()
    if owner is None:
        return f"compress\x00{session_id}"
    return f"compress-http\x00{owner}\x00{session_id}"


@dataclass(frozen=True)
class GatewayRetrieval(FileRetrieval):
    base_url: str = ""
    secret: bytes = field(default=b"", repr=False)

    @classmethod
    def from_env(cls) -> GatewayRetrieval | None:
        if os.getenv("HEADROOM_CCR_RETRIEVAL", "").strip().lower() != "http":
            return None
        from headroom.proxy.helpers import COMPRESSION_CACHE_TTL_SECONDS

        if not persistence_allowed("HTTP CCR"):
            raise ValueError("HTTP CCR requires persistent storage")
        url = os.getenv("HEADROOM_CCR_HTTP_BASE_URL", "").rstrip("/")
        if not re.fullmatch(r"https://[A-Za-z0-9.-]+(?::[0-9]{1,5})?(?:/[A-Za-z0-9._~-]+)*", url):
            raise ValueError("HEADROOM_CCR_HTTP_BASE_URL must be a public HTTPS gateway URL")
        token = os.getenv("HEADROOM_PROXY_TOKEN")
        if not token:
            raise ValueError("HTTP CCR requires HEADROOM_PROXY_TOKEN")
        root = Path(os.getenv("HEADROOM_CCR_HTTP_DIR") or workspace_dir() / "ccr-http")
        if not root.is_absolute():
            raise ValueError("HEADROOM_CCR_HTTP_DIR must be absolute")
        return cls(
            root,
            Path("."),
            ttl=_positive_int("HEADROOM_CCR_HTTP_TTL_SECONDS", 86400),
            max_bytes=_positive_int("HEADROOM_CCR_HTTP_MAX_BYTES", 512 * 1024 * 1024),
            session_idle=COMPRESSION_CACHE_TTL_SECONDS,
            base_url=url,
            secret=token.encode(),
        )

    @contextmanager
    def bind_owner(self, owner: str) -> Iterator[None]:
        token = _owner.set(owner)
        try:
            yield
        finally:
            _owner.reset(token)

    def _handle(self, owner: str, data: bytes, suffix: str) -> str:
        digest = hashlib.sha256(data).digest()
        return (
            hmac.new(self.secret, b"ccr-http\0" + owner.encode() + digest, "sha256").hexdigest()
            + suffix
        )

    @staticmethod
    def _filename(owner: str, handle: str) -> str:
        # Re-derive the storage key on every GET, even for a known valid URL.
        return hashlib.sha256((owner + handle).encode()).hexdigest() + Path(handle).suffix

    def _link_root(self) -> str:
        return f"{self.base_url}/v1/ccr/"

    # Preview, publication and the session manifest use the owner-scoped
    # storage key; the hint carries the handle a GET re-derives it from.
    def _reference(self, text: str) -> tuple[str, str]:
        suffix = Path(super()._file_name(text)).suffix
        return self._names(text.encode(), suffix)

    def _file_name(self, text: str) -> str:
        return self._reference(text)[0]

    def _names(self, data: bytes, suffix: str) -> tuple[str, str]:
        owner = _owner.get()
        if owner is None:
            raise ValueError("HTTP retrieval requires a gateway user")
        handle = self._handle(owner, data, suffix)
        return self._filename(owner, handle), handle

    def _hint(self, path: Path) -> str:
        # FILE_HINT_PREFIX also keeps the replay memo from caching a user's link.
        return f"{FILE_HINT_PREFIX}GET {self._link_root()}{path.name} with gateway authentication"

    def read(self, owner: str, handle: str, offset: int, limit: int | None) -> bytes | None:
        if not _HANDLE.fullmatch(handle):
            return None
        path = self.root / self._filename(owner, handle)
        try:
            with self._locked():
                meta = path.lstat()
                if not stat.S_ISREG(meta.st_mode) or meta.st_mode & 0o077:
                    return None
                if time.time() - meta.st_mtime >= self.ttl:
                    self._sweep()  # Active sessions can still pin this original.
                with path.open("rb") as stream:
                    stream.seek(min(offset, meta.st_size))
                    return stream.read(limit)
        except OSError:
            return None
