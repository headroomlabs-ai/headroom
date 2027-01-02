"""Opt-in file retrieval for a single trusted proxy / agent filesystem."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import stat
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import chain, repeat
from pathlib import Path
from typing import Any

from headroom.paths import persistence_allowed, workspace_dir

logger = logging.getLogger(__name__)
_MARKER = re.compile(
    r"<<ccr:[a-f0-9]{12,24}\b[^>]*>>|Retrieve (?:more|original): hash=[a-f0-9]{12,24}\b"
)
_FILE = re.compile(r"[a-f0-9]{64}\.(?:json|txt)")
_MAX_BYTES = 512 * 1024 * 1024
CLEANUP_INTERVAL_SECONDS = 300
# Starts the hint that replaces a tool result whose original went to a file.
FILE_HINT_PREFIX = "Read full output: "
SAME_FILE_HINT = "[cut, in the same file]"
_SESSION = re.compile(r"\.ccr-session-[0-9a-f]{64}")
# Request tasks propagate this through the proxy's compression executors.
_session: ContextVar[tuple[Path, str] | None] = ContextVar("ccr_file_session", default=None)


# Anonymous gateway turns have no durable session. A shared set in the
# copied request context prevents a later output evicting an earlier one
# from the same response. Reads and updates run under the directory lock.
_turn_files: ContextVar[set[bytes] | None] = ContextVar("ccr_turn_files", default=None)


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    logger.warning("%s must be a positive integer, using %d", name, default)
    return default


async def bind_http_file_session(proxy: Any, request: Any) -> None:
    # The prefix tracker fallback (model + system prompt) spans unrelated chats.
    # Only an explicit session can keep files alive across HTTP requests.
    key = getattr(request, "headers", {}).get("x-headroom-session-id")
    await bind_file_session(proxy, key if isinstance(key, str) and key.strip() else None)


async def bind_file_session(proxy: Any, session_id: str | None) -> None:
    """Renew even on turns where all compressed output is in a frozen prefix."""
    files = saved_files(proxy)
    _turn_files.set(set() if isinstance(files, FileRetrieval) and not session_id else None)
    if not isinstance(files, FileRetrieval) or not session_id:
        _session.set(None)
        return
    name = ".ccr-session-" + hashlib.sha256(session_id.encode()).hexdigest()
    _session.set((files.root, name))
    await asyncio.to_thread(files.renew, name)


def _mode_is(wanted: str) -> bool:
    mode = os.getenv("HEADROOM_CCR_RETRIEVAL", "").strip().lower()
    return mode == wanted and persistence_allowed("CCR files")


def file_retrieval_requested() -> bool:
    return _mode_is("file")


def file_fallback_requested() -> bool:
    return _mode_is("auto")


def saved_files(proxy: Any) -> FileRetrieval | None:
    """Where ``proxy`` keeps originals as files, for every request or only as a fallback."""
    return getattr(proxy, "file_retrieval", None) or getattr(proxy, "file_fallback", None)


@dataclass(frozen=True)
class FileRetrieval:
    root: Path
    agent_root: Path
    ttl: int = 86400
    max_bytes: int = _MAX_BYTES
    session_idle: float = 3900

    @classmethod
    def from_env(cls) -> FileRetrieval | None:
        return cls._configured() if file_retrieval_requested() else None

    @classmethod
    def fallback_from_env(cls) -> FileRetrieval | None:
        """``auto``: files only for a request that offers no retrieval tool."""
        return cls._configured() if file_fallback_requested() else None

    @classmethod
    def _configured(cls) -> FileRetrieval:
        from headroom.proxy.helpers import COMPRESSION_CACHE_TTL_SECONDS

        root = Path(os.getenv("HEADROOM_CCR_FILE_DIR") or workspace_dir() / "ccr-files")
        agent = Path(os.getenv("HEADROOM_CCR_AGENT_DIR") or root)
        if not root.is_absolute() or not agent.is_absolute() or ".." in agent.parts:
            raise ValueError("CCR file and agent directories must be absolute")
        if any(ord(c) < 32 or c in '"\\' for c in str(agent)):
            raise ValueError("Unsafe CCR agent directory")
        return cls(
            root,
            agent,
            ttl=_positive_int("HEADROOM_CCR_FILE_TTL_SECONDS", 86400),
            max_bytes=_positive_int("HEADROOM_CCR_FILE_MAX_BYTES", _MAX_BYTES),
            session_idle=COMPRESSION_CACHE_TTL_SECONDS,
        )

    def _file_name(self, text: str) -> str:
        data = text.encode()
        if len(data) > self.max_bytes:
            raise ValueError("CCR file exceeds quota")
        suffix = ".txt"
        if text.lstrip().startswith(("{", "[")):
            try:
                json.loads(text)
                suffix = ".json"
            except (ValueError, RecursionError):
                pass
        return hashlib.sha256(data).hexdigest() + suffix

    def _reference(self, text: str) -> tuple[str, str]:
        name = self._file_name(text)
        return name, name

    def _hint(self, path: Path) -> str:
        return f"{FILE_HINT_PREFIX}{path}"

    def _link_root(self) -> str:
        return f"{self.agent_root}/"

    def fetched_call_ids(self, messages: list[Any]) -> set[str]:
        """Ids of the tool calls whose arguments name one of our own originals.

        Their results are the original the agent asked for. Compressing one
        only hands back another link to follow. Decided from the call alone,
        so every turn, restart and replica agrees on the same bytes.
        """
        link = re.compile(
            re.escape(self._link_root()) + r"[a-f0-9]{64}\.(?:json|txt)(?![A-Za-z0-9])"
        )

        def names_link(value: Any) -> bool:
            if isinstance(value, str):
                return link.search(value) is not None
            if isinstance(value, dict):
                return any(map(names_link, value.values()))
            return isinstance(value, list) and any(map(names_link, value))

        def arguments(raw: Any) -> Any:
            # A JSON argument string may escape the slashes of a URL.
            if isinstance(raw, str):
                try:
                    return json.loads(raw)
                except (ValueError, RecursionError):
                    pass
            return raw

        ids: set[str] = set()

        def add(call_id: Any, raw: Any) -> None:
            if isinstance(call_id, str) and call_id and names_link(arguments(raw)):
                ids.add(call_id)

        for item in messages:
            if not isinstance(item, dict):
                continue
            # Responses items.
            if item.get("type") in ("function_call", "custom_tool_call", "local_shell_call"):
                add(
                    item.get("call_id"),
                    [arguments(item.get("arguments")), item.get("input"), item.get("action")],
                )
            if item.get("role") != "assistant":
                continue
            content = item.get("content")
            # A Responses call in the /v1/compress view (gateway_responses).
            add(item.get("tool_call_id"), content)
            for call in item.get("tool_calls") or []:
                if isinstance(call, dict) and isinstance(call.get("function"), dict):
                    add(call.get("id"), call["function"].get("arguments"))
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    add(block.get("id"), block.get("input"))
        return ids

    def _publish(self, text: str) -> Path:
        data = text.encode()
        name = self._file_name(text)
        with self._locked(create=True):
            session = _session.get()
            manifest = self.root / session[1] if session and session[0] == self.root else None
            line = name.encode("ascii") + b"\n"
            reserve = 0
            if manifest is not None:
                try:
                    if not stat.S_ISREG(manifest.lstat().st_mode):
                        raise OSError("Invalid CCR session manifest")
                    with manifest.open("rb") as stream:
                        if line in stream:
                            os.utime(manifest, follow_symlinks=False)
                        else:
                            reserve = len(line)
                except FileNotFoundError:
                    reserve = len(line)
            self._write(name, data, reserve)
            if manifest is not None and reserve:
                fd = os.open(
                    manifest, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600
                )
                with os.fdopen(fd, "ab") as stream:
                    stream.write(line)
            turn = _turn_files.get()
            if turn is not None:
                turn.add(name.encode())
        return self.agent_root / name

    @contextmanager
    def _locked(self, *, create: bool = False) -> Iterator[None]:
        if os.name != "posix":
            raise OSError("CCR files require POSIX directory permissions")
        import fcntl

        if create:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if info.st_mode & 0o077 or info.st_uid != os.getuid():
                raise PermissionError("CCR file directory must be private and owned by proxy")
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def renew(self, session: str) -> None:
        try:
            with self._locked():
                path = self.root / session
                if stat.S_ISREG(path.lstat().st_mode):
                    os.utime(path, follow_symlinks=False)
        except FileNotFoundError:
            pass  # No file published for this session yet.
        except OSError as exc:
            logger.warning("CCR session renewal failed (%s)", type(exc).__name__)

    def _sweep(
        self, replacing: Path | None = None, incoming: int = 0, *, dry_run: bool = False
    ) -> None:
        """Expire idle sessions, then prune expired and oldest unpinned files.

        Raises ValueError when ``incoming`` cannot fit beside pinned files.
        ``dry_run`` makes the same decision without removing anything.
        """
        size = incoming
        candidates: list[tuple[int, Path, int]] = []
        now = time.time()
        pinned: set[bytes] = set(_turn_files.get() or ())
        for manifest in self.root.glob(".ccr-session-*"):
            if not _SESSION.fullmatch(manifest.name):
                continue
            meta = manifest.lstat()
            if not stat.S_ISREG(meta.st_mode):
                continue
            if now - meta.st_mtime >= self.session_idle:
                if not dry_run:
                    manifest.unlink()
            else:
                size += meta.st_size
                with manifest.open("rb") as stream:
                    pinned.update(line.rstrip(b"\n") for line in stream)
        for path in self.root.iterdir():
            if not _FILE.fullmatch(path.name):
                continue
            try:
                meta = path.lstat()
                if not stat.S_ISREG(meta.st_mode):
                    continue
                if path == replacing:
                    continue
                if path.name.encode() not in pinned:
                    if now - meta.st_mtime >= self.ttl:
                        if not dry_run:
                            path.unlink()
                        continue
                    candidates.append((meta.st_mtime_ns, path, meta.st_size))
                size += meta.st_size
            except FileNotFoundError:
                continue
        if size <= self.max_bytes:
            return
        # Avoid deleting useful files for an incoming entry that cannot fit.
        if incoming and size - sum(item[2] for item in candidates) > self.max_bytes:
            raise ValueError("CCR directory quota reserved by active sessions")
        if dry_run:
            return
        for _, victim, length in sorted(candidates):
            victim.unlink()
            size -= length
            if size <= self.max_bytes:
                break

    def cleanup(self) -> None:
        try:
            with self._locked():
                self._sweep()
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("CCR cleanup failed (%s)", type(exc).__name__)

    async def cleanup_periodically(self) -> None:
        while True:
            await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)
            await asyncio.to_thread(self.cleanup)

    def _write(self, name: str, data: bytes, reserve: int) -> None:
        target = self.root / name
        # Repeated history normally hits an immutable file. Avoid a directory
        # scan and rewrite on each turn, refreshing only a verified copy.
        try:
            existing = target.lstat()
            if (
                stat.S_ISREG(existing.st_mode)
                and not existing.st_mode & 0o077
                and existing.st_size == len(data)
                and target.read_bytes() == data
            ):
                if reserve:
                    self._sweep(target, len(data) + reserve)
                os.utime(target, follow_symlinks=False)
                return
        except FileNotFoundError:
            pass
        self._sweep(target, len(data) + reserve)
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as tmp:
            try:
                tmp.write(data)
                tmp.close()
                os.replace(tmp.name, target)
            finally:
                Path(tmp.name).unlink(missing_ok=True)

    def render(self, original: str, compressed: str) -> str:
        # Never resolve an input-supplied hash against the shared CCR store.
        # Save only the caller's own tool result, including the full outer
        # document when a compressor replaced several nested values.
        if original == compressed or not _MARKER.search(compressed):
            return compressed
        if _MARKER.search(original):
            return original
        preview = self.preview(original, compressed)
        if preview == original:
            return original
        try:
            self._publish(original)
        except (OSError, ValueError) as exc:
            logger.warning("CCR file unavailable (%s), retaining tool output", type(exc).__name__)
            return original
        return preview

    def preview(self, original: str, compressed: str) -> str:
        """Build a retrieval hint without consuming storage or pinning a file."""
        if original == compressed or not _MARKER.search(compressed) or _MARKER.search(original):
            return compressed
        try:
            # Storage and the hint can use different names (gateway handles).
            name, reference = self._reference(original)
        except (ValueError, RecursionError):
            return original
        path = self.agent_root / reference
        # Make the eviction decision publication would make, counting other
        # sessions' pinned files and this session's manifest line. Publication
        # stays authoritative; the router rolls back admissions it refuses.
        session = _session.get()
        if session and session[0] == self.root:
            line = name.encode("ascii") + b"\n"
            try:
                with self._locked():
                    try:
                        listed = line in (self.root / session[1]).read_bytes()
                    except FileNotFoundError:
                        listed = False
                    incoming = len(original.encode()) + (0 if listed else len(line))
                    self._sweep(self.root / name, incoming, dry_run=True)
            except FileNotFoundError:
                # No directory yet: only this file and its manifest line count.
                if len(original.encode()) + len(line) > self.max_bytes:
                    return original
            except (OSError, ValueError):
                # Unreadable storage, or pinned files leave no room for this one.
                return original
        # Every cut of one result has the same original, so its long path is named once.
        hints = chain([self._hint(path)], repeat(SAME_FILE_HINT))

        def replace(marker: re.Match[str]) -> str:
            # Keep a bare path apart from the marker's closing `]`, quote or
            # full stop, which a reader would take as part of the file name.
            hint = next(hints)
            following = marker.string[marker.end() : marker.end() + 1]
            glued = hint.endswith(path.name) and following and not following.isspace()
            return hint + " " if glued else hint

        rendered = _MARKER.sub(replace, compressed)
        return rendered if len(rendered) < len(original) else original

    def responses_output(self, before: Any, after: Any) -> Any:
        """A shortened Responses tool output that names its file instead of a retrieval hash."""
        if not (isinstance(before, dict) and isinstance(after, dict)):
            return after
        old, new = before.get("output"), after.get("output")
        if isinstance(old, str) and isinstance(new, str):
            return {**after, "output": self.render(old, new)}
        if not (isinstance(old, list) and isinstance(new, list) and len(old) == len(new)):
            return after
        return {
            **after,
            "output": [
                {**b, "text": self.render(a["text"], b["text"])}
                if isinstance(a, dict)
                and isinstance(b, dict)
                and isinstance(a.get("text"), str)
                and isinstance(b.get("text"), str)
                else b
                for a, b in zip(old, new, strict=True)
            ],
        }

    def message(self, before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
        if before == after:
            return after
        old, new = before.get("content"), after.get("content")
        if after.get("role") == "tool" and isinstance(old, str) and isinstance(new, str):
            return {**after, "content": self.render(old, new)}
        if (
            after.get("role") == "tool"
            and isinstance(old, list)
            and len(old) > 1
            and isinstance(new, list)
            and len(new) == 1
            and all(
                isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
                for b in [*old, *new]
            )
        ):
            from headroom.transforms.content_router import _join_tool_result_text_blocks

            original = _join_tool_result_text_blocks(old)
            rendered = self.render(original, new[0]["text"])
            if rendered == original:
                return before
            return {**after, "content": [{**new[0], "text": rendered}]}
        if not isinstance(old, list) or not isinstance(new, list) or len(old) != len(new):
            return after
        blocks = list(new)
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            if not isinstance(a, dict) or not isinstance(b, dict) or a.get("type") != b.get("type"):
                continue
            if b.get("type") == "tool_result" and a.get("tool_use_id") == b.get("tool_use_id"):
                blocks[i] = self.message({**a, "role": "tool"}, {**b, "role": "tool"})
                blocks[i].pop("role", None)
            elif (
                after.get("role") == "tool"
                and isinstance(a.get("text"), str)
                and isinstance(b.get("text"), str)
            ):
                blocks[i] = {**b, "text": self.render(a["text"], b["text"])}
        return {**after, "content": blocks}
