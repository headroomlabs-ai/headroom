"""Tests for serving the proxy on a Unix domain socket (`headroom proxy --uds`).

The socket transport is a plain alternative to a TCP port — see
`headroom/proxy/uds.py` for the rationale and for why it does not restore
Claude Code's Remote Control (GH #1779).
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import os
import shutil
import socket
import stat
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from headroom.cli.proxy import proxy as proxy_cmd
from headroom.proxy.uds import (
    UDS_SUPPORTED,
    UdsError,
    _missing_ancestors,
    _require_safe_existing_parent,
    bind_uds_listener,
    max_uds_path_length,
    prepare_uds_path,
    remove_uds_path,
    require_uds_support,
    serving_uds,
    socket_usage_lines,
)

requires_uds = pytest.mark.skipif(
    not UDS_SUPPORTED, reason="platform has no socket.AF_UNIX (Windows)"
)

# The POSIX temp root. pytest's tmp_path lives under $TMPDIR, which on macOS is a per-user /var/folders/... path deep enough that a socket nested a few levels below it overruns the 104-byte sun_path limit, so the bind-level tests would fail for a reason unrelated to the code under test.
_SHORT_TEMP_ROOT = "/tmp"


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    """A fresh private directory whose paths fit in sun_path on every POSIX platform."""
    path = Path(tempfile.mkdtemp(prefix="hr-uds-", dir=_SHORT_TEMP_ROOT))
    yield path
    shutil.rmtree(path)


try:  # `headroom.proxy.server` pulls in the compiled Rust core.
    import headroom._core  # noqa: F401

    _CORE_BUILT = True
except ImportError:  # pragma: no cover - depends on the local build
    _CORE_BUILT = False

requires_core = pytest.mark.skipif(
    not _CORE_BUILT, reason="headroom._core is not built in this environment"
)


# --------------------------------------------------------------------------
# Platform capability — runs everywhere, since the platform is a parameter.
# --------------------------------------------------------------------------


def test_require_uds_support_rejects_windows() -> None:
    """Windows has neither socket.AF_UNIX nor an asyncio UDS transport."""
    with pytest.raises(UdsError, match="unavailable on this platform"):
        require_uds_support(platform="win32")


def test_require_uds_support_accepts_posix() -> None:
    if not UDS_SUPPORTED:
        pytest.skip("AF_UNIX missing; the platform argument cannot override that")
    require_uds_support(platform="linux")


def test_sun_path_limit_is_platform_specific() -> None:
    """Linux allows 108 bytes, the BSDs and macOS 104. Guessing high truncates."""
    assert max_uds_path_length("linux") == 108
    assert max_uds_path_length("darwin") == 104


def test_cli_rejects_uds_on_windows() -> None:
    """The CLI fails fast with a readable error, not a bind-time OSError."""
    with patch("headroom.proxy.uds.UDS_SUPPORTED", False):
        result = CliRunner().invoke(proxy_cmd, ["--uds", "/tmp/headroom-test.sock"])

    assert result.exit_code != 0
    assert "Unix domain sockets" in result.output
    assert "--port instead" in result.output


# --------------------------------------------------------------------------
# Parent-directory policy — pure logic, so it runs on every platform.
# --------------------------------------------------------------------------


def test_missing_ancestors_lists_only_absent_levels(sock_dir: Path) -> None:
    """Only these get chmod 0700; anything already on disk is left alone."""
    existing = sock_dir / "existing"
    existing.mkdir()

    missing = _missing_ancestors(existing / "a" / "b")

    assert missing == [existing / "a", existing / "a" / "b"]


def test_missing_ancestors_is_empty_for_an_existing_dir(sock_dir: Path) -> None:
    assert _missing_ancestors(sock_dir) == []


class _FakeStat:
    def __init__(self, mode: int, uid: int | None = None) -> None:
        self.st_mode = mode
        self.st_uid = os.geteuid() if uid is None else uid


@pytest.mark.parametrize(
    ("mode", "accepted"),
    [
        (0o700, True),  # owner only
        (0o750, True),  # group may read/traverse, not write
        (0o755, True),  # the common shared-parent case
        (0o770, False),  # any group member could swap the socket
        (0o777, False),  # any local user could
        (0o1777, True),  # /tmp: sticky, so others cannot unlink ours
        (0o1770, True),  # sticky group-writable
    ],
)
@requires_uds
def test_existing_parent_accepted_only_when_others_cannot_swap_the_socket(
    sock_dir: Path, mode: int, accepted: bool
) -> None:
    """The mode is injected rather than applied, so every case runs without chmod."""
    with patch.object(Path, "stat", return_value=_FakeStat(stat.S_IFDIR | mode)):
        if accepted:
            _require_safe_existing_parent(sock_dir)
        else:
            with pytest.raises(UdsError, match="writable by other users"):
                _require_safe_existing_parent(sock_dir)


@requires_uds
@pytest.mark.parametrize(
    ("owner", "accepted"),
    [("self", True), ("root", True), ("other", False)],
)
def test_existing_parent_must_be_owned_by_us_or_root(
    sock_dir: Path, owner: str, accepted: bool
) -> None:
    """A directory's owner can unlink any entry in it, so another user's 0700 directory is not private to us."""
    uid = {"self": os.geteuid(), "root": 0, "other": os.geteuid() + 1}[owner]
    with patch.object(Path, "stat", return_value=_FakeStat(stat.S_IFDIR | 0o700, uid)):
        if accepted:
            _require_safe_existing_parent(sock_dir)
        else:
            with pytest.raises(UdsError, match="is owned by uid"):
                _require_safe_existing_parent(sock_dir)


def test_unreadable_existing_parent_defers_to_bind(sock_dir: Path) -> None:
    """A stat we cannot perform is not evidence of a problem; let bind() rule."""
    with patch.object(Path, "stat", side_effect=PermissionError):
        _require_safe_existing_parent(sock_dir)


# --------------------------------------------------------------------------
# Startup banner — a socket bind must not advertise a broken recipe.
# --------------------------------------------------------------------------


def test_socket_usage_lines_omit_the_unsupported_claude_code_recipe() -> None:
    """Regression: the banner once printed a configuration that cannot work.

    `ANTHROPIC_UNIX_SOCKET=... claude` passes Claude Code's api.anthropic.com
    host check but reclassifies the session as API-key auth, and the session
    then fails to authenticate. Printing it at startup turned a known-negative
    field result into first-party runtime guidance.
    """
    rendered = "\n".join(socket_usage_lines("/run/headroom/proxy.sock"))

    assert "ANTHROPIC_UNIX_SOCKET" not in rendered
    assert "ANTHROPIC_BASE_URL" not in rendered
    assert "claude" not in rendered.lower()


def test_socket_usage_lines_state_the_transport_requirement() -> None:
    """What replaces the recipe has to be useful, not merely absent."""
    path = "/run/headroom/proxy.sock"

    rendered = "\n".join(socket_usage_lines(path))

    assert path in rendered
    assert "HTTP over a Unix socket" in rendered
    assert "curl --unix-socket" in rendered
    assert "serving-on-a-unix-socket" in rendered


def test_socket_usage_lines_name_no_agent() -> None:
    """Transport-neutral: the banner singles out no client."""
    rendered = "\n".join(socket_usage_lines("/run/headroom/proxy.sock")).lower()

    for agent in ("claude", "codex", "opencode", "cursor", "aider", "copilot"):
        assert agent not in rendered, f"banner should not name {agent}"


# --------------------------------------------------------------------------
# Path preparation — needs a real AF_UNIX platform.
# --------------------------------------------------------------------------


@requires_uds
def test_prepare_creates_parent_owner_only(sock_dir: Path) -> None:
    """The directory mode is the access-control boundary for the socket."""
    target = sock_dir / "run" / "headroom.sock"

    resolved = prepare_uds_path(target)

    assert resolved == target
    assert target.parent.is_dir()
    assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700


@requires_uds
def test_prepare_preserves_an_existing_parents_mode(sock_dir: Path) -> None:
    """A caller-owned directory must not be silently tightened to 0700.

    Regression test: `--uds /run/shared/hr.sock` where `/run/shared` is a
    directory someone else set up at 0755 would have locked out every other
    user of that directory.
    """
    parent = sock_dir / "shared"
    parent.mkdir()
    parent.chmod(0o755)
    bystander = parent / "someone-elses.txt"
    bystander.write_text("theirs", encoding="utf-8")

    prepare_uds_path(parent / "headroom.sock")

    assert stat.S_IMODE(parent.stat().st_mode) == 0o755
    assert bystander.read_text(encoding="utf-8") == "theirs"


@requires_uds
def test_prepare_only_chmods_directories_it_creates(sock_dir: Path) -> None:
    """The 0700 applies to the new levels, not to the existing root above them."""
    root = sock_dir / "existing"
    root.mkdir()
    root.chmod(0o755)

    prepare_uds_path(root / "a" / "b" / "headroom.sock")

    assert stat.S_IMODE(root.stat().st_mode) == 0o755
    assert stat.S_IMODE((root / "a").stat().st_mode) == 0o700
    assert stat.S_IMODE((root / "a" / "b").stat().st_mode) == 0o700


@requires_uds
def test_prepare_refuses_a_world_writable_existing_parent(sock_dir: Path) -> None:
    """Without the sticky bit, any local user could swap the socket out."""
    parent = sock_dir / "open"
    parent.mkdir()
    parent.chmod(0o777)

    with pytest.raises(UdsError, match="writable by other users"):
        prepare_uds_path(parent / "headroom.sock")

    assert stat.S_IMODE(parent.stat().st_mode) == 0o777, "the refusal must not mutate"


@requires_uds
def test_prepare_accepts_a_sticky_world_writable_parent(sock_dir: Path) -> None:
    """`/tmp` is 1777: others can add entries but cannot unlink ours."""
    parent = sock_dir / "sticky"
    parent.mkdir()
    parent.chmod(0o1777)

    resolved = prepare_uds_path(parent / "headroom.sock")

    assert resolved.parent == parent
    assert stat.S_IMODE(parent.stat().st_mode) == 0o1777


@requires_uds
def test_prepare_clears_a_stale_socket(sock_dir: Path) -> None:
    """A crashed proxy leaves an inode behind; a restart must not trip on it."""
    target = sock_dir / "stale.sock"
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(str(target))
    dead.close()  # closing without unlinking is exactly the crash case
    assert target.exists()

    prepare_uds_path(target)

    assert not target.exists()


# A tiny ASGI app stands in for the real one so the child starts in well under this.
_SIGTERM_STARTUP_DEADLINE_SECS = 30.0

_SIGTERM_CHILD = """
import sys
from unittest.mock import patch

from headroom.proxy.server import ProxyConfig, run_server


async def app(scope, receive, send):
    if scope["type"] == "http":
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


with patch("headroom.proxy.server.create_app", return_value=app):
    run_server(ProxyConfig(uds=sys.argv[1]), print_banner=False)
"""


@requires_uds
@requires_core
def test_sigterm_removes_the_socket_and_still_exits_by_signal(sock_dir: Path) -> None:
    """uvicorn re-raises SIGTERM after shutdown, which under the default handler skips every finally block."""
    import signal
    import subprocess
    import sys
    import time

    target = sock_dir / "headroom.sock"
    child = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", _SIGTERM_CHILD, str(target)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + _SIGTERM_STARTUP_DEADLINE_SECS
        while True:
            assert child.poll() is None, child.stderr.read().decode() if child.stderr else ""
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(str(target))
                break
            except OSError:
                assert time.monotonic() < deadline, "the proxy never started listening"
                time.sleep(0.1)
            finally:
                probe.close()

        child.send_signal(signal.SIGTERM)
        returncode = child.wait(timeout=_SIGTERM_STARTUP_DEADLINE_SECS)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()

    assert returncode == -signal.SIGTERM
    assert not target.exists(), "the socket file must not outlive the proxy"


@requires_uds
def test_prepare_refuses_a_live_socket(sock_dir: Path) -> None:
    """Two proxies on one socket would silently steal each other's traffic."""
    target = sock_dir / "live.sock"
    live = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    live.bind(str(target))
    live.listen(1)
    try:
        with pytest.raises(UdsError, match="already listening"):
            prepare_uds_path(target)
        assert target.exists(), "the live socket must survive the refusal"
    finally:
        live.close()
        target.unlink(missing_ok=True)


@requires_uds
def test_prepare_never_deletes_a_regular_file(sock_dir: Path) -> None:
    """A typo'd --uds pointing at real data must not destroy it."""
    target = sock_dir / "notes.txt"
    target.write_text("important", encoding="utf-8")

    with pytest.raises(UdsError, match="is not a socket"):
        prepare_uds_path(target)

    assert target.read_text(encoding="utf-8") == "important"


@requires_uds
def test_prepare_rejects_an_oversized_path(sock_dir: Path) -> None:
    """Past sun_path, bind() fails with an ENAMETOOLONG that names nothing."""
    target = sock_dir / ("d" * 120) / "headroom.sock"

    with pytest.raises(UdsError, match="sun_path limit"):
        prepare_uds_path(target)


@requires_uds
def test_oversized_path_advice_does_not_point_at_tmpdir(sock_dir: Path) -> None:
    """On macOS $TMPDIR is a deep per-user /var/folders path, so advising it sends users somewhere that fails the same check."""
    target = sock_dir / ("d" * 120) / "headroom.sock"

    with pytest.raises(UdsError) as excinfo:
        prepare_uds_path(target)

    assert "under $TMPDIR" not in str(excinfo.value)
    assert "/tmp" in str(excinfo.value)


@requires_uds
@pytest.mark.parametrize("parent_mode", [0o755, 0o1777])
def test_bound_socket_is_owner_only_in_a_shared_parent(sock_dir: Path, parent_mode: int) -> None:
    """An existing 0755 or sticky parent is accepted, so the socket's own mode must keep other users out."""
    parent = sock_dir / "shared"
    parent.mkdir()
    parent.chmod(parent_mode)

    listener = bind_uds_listener(prepare_uds_path(parent / "headroom.sock"))
    try:
        assert stat.S_IMODE((parent / "headroom.sock").stat().st_mode) == 0o600
    finally:
        listener.close()

    assert not (parent / "headroom.sock").exists()


@requires_uds
def test_close_leaves_a_successors_socket_alone(sock_dir: Path) -> None:
    """Once this proxy stops accepting, a successor may replace its socket; shutdown must not unlink that one."""
    target = sock_dir / "headroom.sock"
    listener = bind_uds_listener(prepare_uds_path(target))
    listener.sock.close()  # stopped accepting: the file now looks stale
    successor = bind_uds_listener(prepare_uds_path(target))
    try:
        listener.close()

        assert target.is_socket(), "the successor's socket must survive"
    finally:
        successor.close()

    assert not target.exists()


@requires_uds
def test_close_leaves_reused_inode_successor_alone(sock_dir: Path) -> None:
    """On Linux ext4/overlayfs a successor often reuses (st_dev, st_ino); st_ctime_ns differs."""
    from types import SimpleNamespace

    target = sock_dir / "headroom.sock"
    listener = bind_uds_listener(prepare_uds_path(target))
    reused = SimpleNamespace(
        st_dev=listener.device,
        st_ino=listener.inode,
        st_ctime_ns=listener.changed_ns + 1,
    )
    try:
        with patch.object(Path, "lstat", return_value=reused):
            listener.close()
        assert target.is_socket(), "a successor socket reusing (dev, ino) must survive"
    finally:
        target.unlink(missing_ok=True)


@requires_uds
def test_close_tolerates_an_already_removed_file(sock_dir: Path) -> None:
    target = sock_dir / "headroom.sock"
    listener = bind_uds_listener(prepare_uds_path(target))
    target.unlink()

    listener.close()

    assert not target.exists()


@requires_uds
def test_remove_uds_path_is_socket_only(sock_dir: Path) -> None:
    """Cleanup helper must remain narrow and never raise."""
    sock_path = sock_dir / "gone.sock"
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(sock_path))
    sock.close()
    regular = sock_dir / "keep.txt"
    regular.write_text("keep", encoding="utf-8")

    remove_uds_path(sock_path)
    remove_uds_path(regular)
    remove_uds_path(sock_dir / "does-not-exist.sock")

    assert not sock_path.exists()
    assert regular.exists()


@requires_uds
def test_overlapping_startup_is_refused_while_first_listener_is_bound(sock_dir: Path) -> None:
    """A second startup must not unlink a live first listener during startup."""
    target = sock_dir / "headroom.sock"
    first_path = prepare_uds_path(target)
    with serving_uds(first_path) as first:
        before = target.lstat()
        with pytest.raises(UdsError, match="already listening"):
            prepare_uds_path(target)
        with pytest.raises(UdsError, match="already listening"):
            bind_uds_listener(target)

        after = target.lstat()
        assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)

        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.settimeout(1.0)
            client.connect(str(target))
            conn, _ = first.sock.accept()
            conn.close()
        finally:
            client.close()

    assert not target.exists()


@requires_uds
def test_startup_interleaving_after_chmod_cannot_unlink_or_steal_inode(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pausing startup A right after real chmod must block startup B from unlinking or binding."""
    import threading

    target = sock_dir / "headroom.sock"
    real_chmod = os.chmod
    a_after_chmod = threading.Event()
    resume_a = threading.Event()
    result_a: dict[str, object] = {}

    def pausing_chmod(path: os.PathLike[str] | str | int, mode: int, *args, **kwargs):
        real_chmod(path, mode, *args, **kwargs)
        if not isinstance(path, int) and Path(path) == target:
            a_after_chmod.set()
            assert resume_a.wait(timeout=5.0)

    monkeypatch.setattr("headroom.proxy.uds.os.chmod", pausing_chmod)

    def start_a() -> None:
        try:
            resolved = prepare_uds_path(target)
            result_a["listener"] = bind_uds_listener(resolved)
        except BaseException as exc:
            result_a["error"] = exc

    thread_a = threading.Thread(target=start_a)
    thread_a.start()
    try:
        assert a_after_chmod.wait(timeout=5.0)
        before = target.lstat()

        with pytest.raises(UdsError, match="already listening"):
            prepare_uds_path(target)
        with pytest.raises(UdsError, match="already listening"):
            bind_uds_listener(target)

        after = target.lstat()
        assert (after.st_dev, after.st_ino, after.st_ctime_ns) == (
            before.st_dev,
            before.st_ino,
            before.st_ctime_ns,
        )
    finally:
        resume_a.set()
        thread_a.join(timeout=5.0)

    assert "error" not in result_a, result_a.get("error")
    listener_a = result_a["listener"]
    assert hasattr(listener_a, "sock")
    try:
        # Darwin returns ENOPROTOOPT for SO_ACCEPTCONN on AF_UNIX sockets; Linux checks it directly, and connect()+accept() below covers both.
        try:
            assert listener_a.sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) != 0
        except OSError as exc:
            if exc.errno != errno.ENOPROTOOPT:
                raise
        live = target.lstat()
        assert (live.st_dev, live.st_ino, live.st_ctime_ns) == (
            listener_a.device,
            listener_a.inode,
            listener_a.changed_ns,
        )
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.settimeout(1.0)
            client.connect(str(target))
            conn, _ = listener_a.sock.accept()
            conn.close()
        finally:
            client.close()
    finally:
        listener_a.close()

    assert not target.exists()


@requires_uds
def test_shutdown_cleanup_coordinates_with_concurrent_startup(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shutdown cleanup holds the lifecycle lock across close/lstat/unlink."""
    import threading
    import time

    # Case 1: long pause inside A.close() rejects concurrent startup B without clobbering A.
    target = sock_dir / "long.sock"
    listener_a = bind_uds_listener(prepare_uds_path(target))
    real_lstat = Path.lstat
    paused = threading.Event()
    resume = threading.Event()

    def pausing_lstat(self: Path, *args, **kwargs):
        if self == target and threading.current_thread() is thread_a:
            paused.set()
            assert resume.wait(timeout=5.0)
        return real_lstat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", pausing_lstat)
    thread_a = threading.Thread(target=listener_a.close)
    thread_a.start()
    try:
        assert paused.wait(timeout=5.0)
        with pytest.raises(UdsError, match="already listening"):
            prepare_uds_path(target)
        with pytest.raises(UdsError, match="already listening"):
            bind_uds_listener(target)
        assert target.is_socket()
    finally:
        resume.set()
        thread_a.join(timeout=5.0)
    assert not target.exists()

    # Case 2: brief pause (10ms) inside A.close() lets successor B wait and bind cleanly.
    target_b = sock_dir / "brief.sock"
    listener_a2 = bind_uds_listener(prepare_uds_path(target_b))
    paused_b = threading.Event()

    def brief_lstat(self: Path, *args, **kwargs):
        if self == target_b and threading.current_thread() is thread_a2:
            paused_b.set()
            time.sleep(0.01)
        return real_lstat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", brief_lstat)
    thread_a2 = threading.Thread(target=listener_a2.close)
    thread_a2.start()
    assert paused_b.wait(timeout=5.0)
    listener_b = bind_uds_listener(prepare_uds_path(target_b))
    try:
        thread_a2.join(timeout=5.0)
        assert target_b.is_socket()
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.settimeout(1.0)
            client.connect(str(target_b))
            conn, _ = listener_b.sock.accept()
            conn.close()
        finally:
            client.close()
    finally:
        listener_b.close()
    assert not target_b.exists()


@requires_uds
def test_lock_probe_uses_shared_lock_on_readonly_fd(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read-only probe must use LOCK_SH (not LOCK_EX) for Linux NFS compatibility."""
    import fcntl

    from headroom.proxy import uds

    target = sock_dir / "nfs.sock"
    lock_path = sock_dir / ".nfs.sock.lock"
    lock_path.write_bytes(uds._UDS_LOCK_MAGIC)
    seen_ops: list[int] = []
    real_flock = fcntl.flock

    def recording_flock(fd: int, op: int) -> None:
        seen_ops.append(op)
        real_flock(fd, op)

    monkeypatch.setattr(uds.fcntl, "flock", recording_flock)
    assert uds._lock_is_held(target) is False
    assert (fcntl.LOCK_SH | fcntl.LOCK_NB) in seen_ops
    assert (fcntl.LOCK_EX | fcntl.LOCK_NB) not in seen_ops
    assert fcntl.LOCK_EX not in seen_ops

    with uds._uds_lifecycle_lock(target, blocking=True):
        seen_ops.clear()
        assert uds._lock_is_held(target, timeout=0.01) is True
        assert (fcntl.LOCK_SH | fcntl.LOCK_NB) in seen_ops
        assert (fcntl.LOCK_EX | fcntl.LOCK_NB) not in seen_ops
        assert fcntl.LOCK_EX not in seen_ops


@requires_uds
@pytest.mark.parametrize("contents", [b"operator notes\n", b""])
def test_lock_path_preserves_preexisting_user_file(sock_dir: Path, contents: bytes) -> None:
    """An unrecognized file at the sidecar lock path must survive untouched."""
    from headroom.proxy.uds import validate_uds_path

    target = sock_dir / "headroom.sock"
    lock_path = sock_dir / ".headroom.sock.lock"
    lock_path.write_bytes(contents)
    os.chmod(lock_path, 0o644)

    for fn in (validate_uds_path, prepare_uds_path, bind_uds_listener):
        with pytest.raises(UdsError, match="not a Headroom lock file"):
            fn(target)

    assert lock_path.exists()
    assert lock_path.read_bytes() == contents
    assert stat.S_IMODE(lock_path.lstat().st_mode) == 0o644
    assert not list(sock_dir.glob("*.tmp"))


@requires_uds
def test_lock_publication_fails_cleanly_when_hard_links_unsupported(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When os.link is unavailable, fail closed without creating an untagged sidecar."""
    from headroom.proxy.uds import validate_uds_path

    def _no_link(_src: object, _dst: object) -> None:
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "link", _no_link)
    target = sock_dir / "headroom.sock"
    for fn in (prepare_uds_path, bind_uds_listener):
        with pytest.raises(UdsError, match="atomic lockfile publication"):
            fn(target)
    assert list(sock_dir.iterdir()) == []

    # A pre-existing empty user file stays untouched on the same mount too.
    lock_path = sock_dir / ".headroom.sock.lock"
    lock_path.write_bytes(b"")
    os.chmod(lock_path, 0o644)
    for fn in (validate_uds_path, prepare_uds_path):
        with pytest.raises(UdsError, match="not a Headroom lock file"):
            fn(target)
    with pytest.raises(UdsError, match="atomic lockfile publication"):
        bind_uds_listener(target)
    assert lock_path.exists()
    assert lock_path.read_bytes() == b""
    assert stat.S_IMODE(lock_path.lstat().st_mode) == 0o644
    assert not list(sock_dir.glob("*.tmp"))


@requires_uds
def test_lock_path_refuses_planted_fifo_without_blocking(sock_dir: Path) -> None:
    """A FIFO planted at the sidecar lock path must fail promptly without hanging."""
    from headroom.proxy.uds import validate_uds_path

    target = sock_dir / "headroom.sock"
    lock_path = sock_dir / ".headroom.sock.lock"
    os.mkfifo(lock_path, 0o600)

    with pytest.raises(UdsError, match="not a regular file"):
        validate_uds_path(target)
    with pytest.raises(UdsError, match="not a regular file"):
        prepare_uds_path(target)
    with pytest.raises(UdsError, match="not a regular file"):
        bind_uds_listener(target)


@requires_uds
def test_clean_shutdown_leaves_no_lock_file_and_coordinates_concurrent_unlink(
    sock_dir: Path,
) -> None:
    """Steady-state serving and shutdown leave no lockfile; concurrent waiters still serialize."""
    import threading
    import time

    from headroom.proxy.uds import _uds_lifecycle_lock

    target = sock_dir / "clean.sock"
    listener = bind_uds_listener(prepare_uds_path(target))
    try:
        assert sorted(p.name for p in sock_dir.iterdir()) == ["clean.sock"]
    finally:
        listener.close()
    assert list(sock_dir.iterdir()) == []

    # Waiter contending on a lockfile that is unlinked upon release still serializes.
    order: list[str] = []
    entered = threading.Event()
    waiter_done = threading.Event()

    def holder() -> None:
        with _uds_lifecycle_lock(target, blocking=True):
            order.append("holder-enter")
            entered.set()
            time.sleep(0.05)
            order.append("holder-exit")

    def waiter() -> None:
        assert entered.wait(timeout=5.0)
        with _uds_lifecycle_lock(target, blocking=False, timeout=1.0):
            order.append("waiter-enter")
        waiter_done.set()

    t1 = threading.Thread(target=holder)
    t2 = threading.Thread(target=waiter)
    t1.start()
    t2.start()
    assert waiter_done.wait(timeout=5.0)
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert order == ["holder-enter", "holder-exit", "waiter-enter"]
    assert list(sock_dir.iterdir()) == []


# --------------------------------------------------------------------------
# Server wiring — uvicorn is mocked, so this runs on every platform.
# --------------------------------------------------------------------------


def _bind_kwargs_for(**config_kwargs: object) -> dict[str, object]:
    """Run run_server far enough to capture what it would bind to."""
    from headroom.proxy.server import ProxyConfig, run_server

    captured: dict[str, object] = {}

    def fake_run_uvicorn(  # noqa: ANN202
        app_target,  # noqa: ANN001
        bind_kwargs,  # noqa: ANN001
        workers,  # noqa: ANN001
        limit_concurrency,  # noqa: ANN001
        log_level,  # noqa: ANN001
        uvicorn_kwargs,  # noqa: ANN001
    ):
        captured.update(bind_kwargs)
        if "fd" in bind_kwargs:
            bound = socket.socket(fileno=os.dup(bind_kwargs["fd"]))
            try:
                captured["socket_mode"] = stat.S_IMODE(os.stat(bound.getsockname()).st_mode)
            finally:
                bound.close()

    with (
        patch("headroom.proxy.server._run_uvicorn", side_effect=fake_run_uvicorn),
        patch("headroom.proxy.server.create_app"),
    ):
        run_server(ProxyConfig(**config_kwargs), print_banner=False)  # type: ignore[arg-type]

    return captured


@requires_core
def test_run_server_binds_host_and_port_by_default() -> None:
    bind = _bind_kwargs_for(host="127.0.0.1", port=9123)

    assert bind == {"host": "127.0.0.1", "port": 9123}


@requires_uds
@requires_core
def test_run_server_binds_the_socket_instead_of_a_port(sock_dir: Path) -> None:
    """uvicorn treats uds and host/port as alternatives; passing both is an error."""
    target = sock_dir / "headroom.sock"

    bind = _bind_kwargs_for(host="127.0.0.1", port=9123, uds=str(target))

    assert set(bind) == {"fd", "socket_mode"}
    assert bind["socket_mode"] == 0o600, "uvicorn must receive a socket already narrowed to 0600"


@requires_uds
@requires_core
def test_run_server_removes_the_socket_on_exit(sock_dir: Path) -> None:
    """A crash inside uvicorn must not leave an inode that blocks the restart."""
    from headroom.proxy.server import ProxyConfig, run_server

    target = sock_dir / "headroom.sock"

    def bind_then_fail(  # noqa: ANN202
        app_target,  # noqa: ANN001
        bind_kwargs,  # noqa: ANN001
        workers,  # noqa: ANN001
        limit_concurrency,  # noqa: ANN001
        log_level,  # noqa: ANN001
        uvicorn_kwargs,  # noqa: ANN001
    ):
        raise KeyboardInterrupt

    with (
        patch("headroom.proxy.server._run_uvicorn", side_effect=bind_then_fail),
        patch("headroom.proxy.server.create_app"),
        pytest.raises(KeyboardInterrupt),
    ):
        run_server(ProxyConfig(uds=str(target)), print_banner=False)

    assert not target.exists()


# --------------------------------------------------------------------------
# Per-instance state: a socket proxy is not identified by the port it ignores.
# --------------------------------------------------------------------------


@requires_core
def test_instance_key_separates_socket_proxies_from_each_other_and_from_tcp() -> None:
    from headroom.proxy.models import ProxyConfig

    tcp = ProxyConfig(port=8787)
    first = ProxyConfig(port=8787, uds="/tmp/hr-a/proxy.sock")
    second = ProxyConfig(port=8787, uds="/tmp/hr-b/proxy.sock")

    assert tcp.instance_key == 8787
    keys = {tcp.instance_key, first.instance_key, second.instance_key}
    assert len(keys) == 3
    assert str(first.instance_key).startswith("uds-")


@requires_core
def test_socket_proxy_state_is_not_named_after_the_ignored_port(sock_dir: Path) -> None:
    """`--uds X --port 8798` must not name its beacon lock or sidecar socket after 8798."""
    from headroom import paths
    from headroom.cli.proxy import default_embedding_socket
    from headroom.proxy.models import ProxyConfig

    config = ProxyConfig(port=8798, uds=str(sock_dir / "proxy.sock"))

    assert "8798" not in paths.beacon_lock_path(config.instance_key).name
    assert "8798" not in default_embedding_socket(config)
    assert len(default_embedding_socket(config).encode()) < max_uds_path_length()


@requires_uds
@requires_core
def test_relative_and_absolute_spellings_share_one_instance_key(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom.proxy.models import ProxyConfig

    monkeypatch.chdir(sock_dir)

    relative = ProxyConfig(uds="proxy.sock").instance_key
    absolute = ProxyConfig(uds=str(Path.cwd() / "proxy.sock")).instance_key

    assert relative == absolute


@requires_core
def test_socket_proxy_runtime_log_is_keyed_by_instance(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--uds X --port 8798` must not write the runtime log of a TCP proxy on 8798."""
    from headroom.proxy import server
    from headroom.proxy.models import ProxyConfig

    keys: list[int | str] = []
    monkeypatch.setattr(
        server, "_setup_file_logging", lambda key, process_id=None: keys.append(key)
    )
    config = ProxyConfig(port=8798, uds=str(sock_dir / "proxy.sock"))

    server.create_app(config)

    assert keys == [config.instance_key]


def test_perf_reader_includes_a_socket_proxy_runtime_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom import paths
    from headroom.perf import analyzer

    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    log = paths.proxy_log_path("uds-" + hashlib.sha256(b"/run/proxy.sock").hexdigest())
    log.parent.mkdir(parents=True)
    log.write_text(
        "2026-08-22 10:00:00,000 - headroom.proxy - INFO - [hr_uds] PERF model=model-UDS\n"
    )

    report = analyzer.parse_log_files(last_n_hours=0.0)

    assert {r.request_id for r in report.perf_records} == {"hr_uds"}


@requires_core
def test_orphan_watchdog_reads_markers_for_its_own_instance(
    sock_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A socket proxy must not stay alive on the wrap markers of a TCP proxy on its ignored port."""
    from types import SimpleNamespace

    from headroom.proxy import orphan_watchdog
    from headroom.proxy.models import ProxyConfig

    config = ProxyConfig(port=8798, uds=str(sock_dir / "proxy.sock"))
    proxy = SimpleNamespace(
        config=config,
        ws_sessions=SimpleNamespace(active_count=lambda: 0),
        active_request_count=0,
        activity_generation=0,
    )
    keys: list[int | str] = []

    def clients_dir(key: int | str) -> Path:
        keys.append(key)
        return tmp_path

    monkeypatch.setattr(orphan_watchdog, "proxy_clients_dir", clients_dir)

    asyncio.run(
        orphan_watchdog.orphan_watchdog_loop(
            proxy, grace_seconds=0.0, interval_seconds=0.0, stop=lambda: None
        )
    )

    assert keys == [config.instance_key]


# --------------------------------------------------------------------------
# Listen-address conflicts: a socket path never silently overrides a port.
# --------------------------------------------------------------------------


@requires_uds
@pytest.mark.parametrize(
    ("args", "env", "named"),
    [
        (["--uds", "/tmp/hr.sock", "--port", "8798"], {}, "--port"),
        (["--uds", "/tmp/hr.sock", "--host", "127.0.0.1"], {}, "--host"),
        (["--uds", "/tmp/hr.sock"], {"HEADROOM_PORT": "8798"}, "--port"),
        (["--port", "8798"], {"HEADROOM_UDS": "/tmp/hr.sock"}, "--port"),
    ],
)
def test_uds_with_an_explicit_tcp_address_is_a_usage_error(
    args: list[str], env: dict[str, str], named: str
) -> None:
    result = CliRunner().invoke(proxy_cmd, args, env=env)

    assert result.exit_code == 2, result.output
    assert "cannot be combined with" in result.output
    assert named in result.output


def test_headroom_uds_is_not_claimed_by_the_install_manifest() -> None:
    """No install manifest sets HEADROOM_UDS, and supervised installs reject persisting it."""
    from headroom.settings_store import SETTINGS

    (field,) = [f for f in SETTINGS if f.env == "HEADROOM_UDS"]
    assert not field.manifest_managed
    assert field.supervised_unsupported is True
    assert "manifest" not in field.help
    assert "supervised" in field.help


@requires_core
@pytest.mark.parametrize("mode", ["service", "docker"])
def test_supervised_install_rejects_persisting_uds_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Supervised TCP deployments must reject non-empty uds writes so restarts stay healthy."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom import settings_store
    from headroom.install import runtime as install_runtime
    from headroom.proxy.models import ProxyConfig
    from headroom.proxy.server import create_app

    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.delenv("HEADROOM_SETTINGS_PATH", raising=False)
    monkeypatch.setattr(install_runtime, "detect_current_deployment", lambda: (object(), mode))
    app = create_app(ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False))
    client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345))

    schema = client.get("/settings/schema")
    assert schema.status_code == 200
    (uds_field,) = [f for f in schema.json()["fields"] if f["key"] == "uds"]
    assert uds_field["supervised_unsupported"] is True

    for endpoint, payload in [
        ("/settings", {"values": {"uds": "/tmp/hr.sock"}}),
        ("/settings", {"values": {"HEADROOM_UDS": "/tmp/hr.sock"}}),
        ("/settings/apply", {"values": {"uds": "/tmp/hr.sock"}}),
    ]:
        resp = client.post(endpoint, json=payload)
        assert resp.status_code == 422, (endpoint, payload, resp.text)
        assert "uds" in resp.json()["field_errors"]
    assert settings_store.load() == {}

    cleared = client.post("/settings", json={"values": {"uds": None}})
    assert cleared.status_code == 200, cleared.text

    monkeypatch.setattr(install_runtime, "detect_current_deployment", lambda: (None, "foreground"))
    fg = client.post("/settings", json={"values": {"uds": "/tmp/hr.sock"}})
    assert fg.status_code == 200, fg.text
    assert settings_store.load() == {"uds": "/tmp/hr.sock"}


@requires_core
def test_wrap_owned_proxy_rejects_persisting_uds_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wrap-owned proxies always bind TCP --port and must reject saving non-empty uds paths."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom import settings_store
    from headroom.install import runtime as install_runtime
    from headroom.proxy.models import ProxyConfig
    from headroom.proxy.server import create_app

    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.delenv("HEADROOM_SETTINGS_PATH", raising=False)
    monkeypatch.setattr(install_runtime, "detect_current_deployment", lambda: (None, "foreground"))
    monkeypatch.setenv("HEADROOM_WRAP_OWNED", "1")
    app = create_app(ProxyConfig(cache_enabled=False, rate_limit_enabled=False, log_requests=False))
    client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345))

    schema = client.get("/settings/schema")
    assert schema.status_code == 200
    body = schema.json()
    assert body["supervised"] is False
    assert body["wrap_owned"] is True

    for endpoint, payload in [
        ("/settings", {"values": {"uds": "/tmp/hr.sock"}}),
        ("/settings", {"values": {"HEADROOM_UDS": "/tmp/hr.sock"}}),
        ("/settings/apply", {"values": {"uds": "/tmp/hr.sock"}}),
    ]:
        resp = client.post(endpoint, json=payload)
        assert resp.status_code == 422, (endpoint, payload, resp.text)
        assert "uds" in resp.json()["field_errors"]
        assert "wrap-owned" in resp.json()["field_errors"]["uds"]
    assert settings_store.load() == {}

    # Clearing a previously stored uds path remains allowed on wrap-owned proxies.
    settings_store.save({"uds": "/tmp/old.sock"})
    cleared = client.post("/settings", json={"values": {"uds": None}})
    assert cleared.status_code == 200, cleared.text
    assert settings_store.load() == {}

    # Standalone foreground proxies can still save uds.
    monkeypatch.delenv("HEADROOM_WRAP_OWNED", raising=False)
    fg_schema = client.get("/settings/schema")
    assert fg_schema.status_code == 200
    assert fg_schema.json()["wrap_owned"] is False
    fg = client.post("/settings", json={"values": {"uds": "/tmp/hr.sock"}})
    assert fg.status_code == 200, fg.text
    assert settings_store.load() == {"uds": "/tmp/hr.sock"}


def test_settings_template_locks_supervised_unsupported_fields() -> None:
    html = (
        Path(__file__).resolve().parents[1] / "headroom/dashboard/templates/settings.html"
    ).read_text(encoding="utf-8")
    assert "field.supervised_unsupported" in html
    assert "Unsupported on supervised docker/service installs" in html
    assert "this.wrapOwned" in html
    assert "Unsupported on wrap-owned proxies" in html


# --------------------------------------------------------------------------
# cc-switch reconciler: it writes a TCP URL, so it cannot serve a socket proxy.
# --------------------------------------------------------------------------


@requires_uds
def test_cli_refuses_the_cc_switch_reconciler_with_uds() -> None:
    result = CliRunner().invoke(
        proxy_cmd, ["--uds", "/tmp/hr.sock"], env={"HEADROOM_CC_SWITCH_RECONCILE": "1"}
    )

    assert result.exit_code == 1, result.output
    assert "HEADROOM_CC_SWITCH_RECONCILE" in result.output
    assert "Traceback" not in result.output


def test_reconciler_refusal_applies_only_to_socket_listeners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_app calls this too, so `python -m headroom.proxy.server` is covered."""
    from headroom.proxy.cc_switch_reconciler import refuse_unix_socket_listener

    monkeypatch.setenv("HEADROOM_CC_SWITCH_RECONCILE", "1")
    refuse_unix_socket_listener(None)
    with pytest.raises(ValueError, match="does not listen on"):
        refuse_unix_socket_listener("/tmp/hr.sock")

    monkeypatch.delenv("HEADROOM_CC_SWITCH_RECONCILE")
    refuse_unix_socket_listener("/tmp/hr.sock")


# --------------------------------------------------------------------------
# Trust model: a socket peer is local for admin routes but cannot pick a partition.
# --------------------------------------------------------------------------


def test_socket_caller_cannot_select_a_memory_partition(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pins the documented trust model: no peer address means no header trust."""
    from types import SimpleNamespace

    from headroom.proxy.identity import USER_ID_HEADER, resolve_memory_identity

    monkeypatch.delenv("HEADROOM_PROXY_TOKEN", raising=False)
    socket_request = SimpleNamespace(client=None, headers={USER_ID_HEADER: "someone-else"})

    assert resolve_memory_identity(socket_request, default="proxy-owner") == "proxy-owner"


def test_socket_caller_fails_closed_for_loopback_only_routes() -> None:
    """Missing peer addresses fail closed on main: operator routes 404 and token auth applies."""
    from headroom.proxy.loopback_guard import is_loopback_host

    assert not is_loopback_host(None)


# --------------------------------------------------------------------------
# Startup output: one-line path errors before the banner, absolute paths in it.
# --------------------------------------------------------------------------


@requires_uds
@requires_core
def test_cli_reports_an_unusable_path_in_one_line_before_the_banner() -> None:
    target = f"/tmp/{'d' * 120}/headroom.sock"

    result = CliRunner().invoke(proxy_cmd, ["--uds", target])

    assert result.exit_code == 1, result.output
    assert "sun_path limit" in result.output
    assert "HEADROOM PROXY" not in result.output
    assert "Traceback" not in result.output


@requires_uds
@requires_core
@pytest.mark.parametrize("backend", ["anthropic", "litellm-vertex"])
def test_cli_banner_prints_the_absolute_socket_path_and_no_tcp_url(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    monkeypatch.chdir(sock_dir)
    with (
        patch("headroom.proxy.server.run_server"),
        patch("headroom.cli.proxy.preflight_backend"),
    ):
        result = CliRunner().invoke(
            proxy_cmd, ["--uds", "proxy.sock", "--backend", backend, "--no-telemetry"]
        )

    assert result.exit_code == 0, result.output
    assert f"unix:{Path.cwd() / 'proxy.sock'}" in result.output
    assert "ANTHROPIC_BASE_URL=http" not in result.output


@requires_uds
@requires_core
def test_module_entry_point_accepts_uds_and_refuses_it_with_a_port(sock_dir: Path) -> None:
    import subprocess
    import sys

    help_text = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "headroom.proxy.server", "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--uds" in help_text

    refused = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "headroom.proxy.server",
            "--uds",
            str(sock_dir / "proxy.sock"),
            "--port",
            "8798",
        ],
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 2
    assert "--uds cannot be combined with --port" in refused.stderr


# --------------------------------------------------------------------------
# Multiple workers: each uvicorn worker rebuilds the config and serves the socket.
# --------------------------------------------------------------------------


@requires_uds
@requires_core
def test_worker_config_from_the_payload_keeps_the_socket_identity(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker rebuilds the parent's config from the payload run_server exports."""
    import json

    from headroom.proxy.models import ProxyConfig
    from headroom.proxy.server import (
        _MULTI_WORKER_CONFIG_ENV,
        _proxy_config_from_env,
        _proxy_config_payload,
    )

    parent = ProxyConfig(uds=str(sock_dir / "proxy.sock"), worker_processes=2)
    monkeypatch.delenv("HEADROOM_UDS", raising=False)
    monkeypatch.setenv(_MULTI_WORKER_CONFIG_ENV, json.dumps(_proxy_config_payload(parent)))

    worker = _proxy_config_from_env()

    assert worker.uds == parent.uds
    assert worker.instance_key == parent.instance_key


@requires_uds
@requires_core
def test_worker_config_from_the_environment_reads_headroom_uds(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a payload the worker reads HEADROOM_* variables, HEADROOM_UDS among them."""
    from headroom.proxy.models import ProxyConfig
    from headroom.proxy.server import _MULTI_WORKER_CONFIG_ENV, _proxy_config_from_env

    target = str(sock_dir / "proxy.sock")
    monkeypatch.delenv(_MULTI_WORKER_CONFIG_ENV, raising=False)
    monkeypatch.setenv("HEADROOM_UDS", target)

    worker = _proxy_config_from_env()

    assert worker.uds == target
    assert worker.instance_key == ProxyConfig(uds=target).instance_key


# Two real workers each build the full app, which takes several seconds per worker.
_MULTI_WORKER_DEADLINE_SECS = 90.0
_MULTI_WORKER_COUNT = 2

_MULTI_WORKER_CHILD = """
import sys

from headroom.proxy.server import ProxyConfig, run_server

run_server(
    ProxyConfig(
        uds=sys.argv[1], disable_kompress=True, subscription_tracking_enabled=False
    ),
    workers=int(sys.argv[2]),
    print_banner=False,
)
"""


def _descendants(root: int) -> set[int]:
    """Every live process below *root*, read from ``ps`` so it works on Linux and macOS."""
    listing = subprocess.run(  # noqa: S603
        ["ps", "-A", "-o", "pid=,ppid="],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    children: dict[int, list[int]] = {}
    for line in listing.splitlines():
        pid, ppid = (int(field) for field in line.split())
        children.setdefault(ppid, []).append(pid)
    found: set[int] = set()
    pending = [root]
    while pending:
        for child in children.get(pending.pop(), []):
            found.add(child)
            pending.append(child)
    return found


def _tcp_listeners(pids: set[int]) -> str:
    """``lsof`` lines for any TCP socket in LISTEN state held by *pids*; empty when there are none."""
    return subprocess.run(  # noqa: S603
        [  # noqa: S607
            "lsof",
            "-nP",
            "-a",
            "-p",
            ",".join(str(pid) for pid in sorted(pids)),
            "-iTCP",
            "-sTCP:LISTEN",
        ],
        capture_output=True,
        text=True,
    ).stdout


def _worker_logs(logs_dir: Path, instance_key: int | str) -> dict[int, Path]:
    """Per-worker runtime logs by pid; each worker names its log after the instance key."""
    prefix = f"proxy-{instance_key}-"
    return {
        int(log.name[len(prefix) : -len(".log")]): log for log in logs_dir.glob(f"{prefix}*.log")
    }


def _get_health(target: Path) -> int:
    import httpx

    with httpx.Client(transport=httpx.HTTPTransport(uds=str(target))) as client:
        return client.get("http://localhost/health", timeout=10).status_code


def _accepting(target: Path) -> bool:
    """Whether a connection to *target* succeeds; a worker writes its log before it listens."""
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.connect(str(target))
    except ConnectionRefusedError:
        return False
    finally:
        probe.close()
    return True


def _wait_for_workers(
    child: subprocess.Popen[bytes],
    target: Path,
    logs_dir: Path,
    instance_key: int | str,
    exclude: set[int],
) -> set[int]:
    """Wait until every worker is a live child with its own log and the socket accepts."""
    import time

    deadline = time.monotonic() + _MULTI_WORKER_DEADLINE_SECS
    while True:
        assert child.poll() is None, "the proxy exited before its workers started"
        workers = (set(_worker_logs(logs_dir, instance_key)) & _descendants(child.pid)) - exclude
        if len(workers) == _MULTI_WORKER_COUNT and _accepting(target):
            return workers
        assert time.monotonic() < deadline, f"workers never started; saw {workers}"
        time.sleep(0.2)


def _wait_until_every_worker_answers(
    target: Path, logs: dict[int, Path], workers: set[int]
) -> None:
    """Send requests over the socket until each worker's own log records one."""
    import time

    deadline = time.monotonic() + _MULTI_WORKER_DEADLINE_SECS
    while True:
        assert _get_health(target) == 200
        answered = {pid for pid in workers if "path=/health " in logs[pid].read_text()}
        if answered == workers:
            return
        assert time.monotonic() < deadline, f"only {answered} of {workers} answered"


@requires_uds
@requires_core
@pytest.mark.skipif(shutil.which("lsof") is None, reason="needs lsof to list TCP listeners")
def test_workers_serve_one_owner_only_socket_and_no_tcp_port(sock_dir: Path) -> None:
    """Every worker accepts on the parent's socket and runs under its socket identity.

    Covers the whole multi-worker lifecycle: no process in the tree listens on TCP, the
    socket stays 0600 across a worker restart, uvicorn replaces a worker killed with
    SIGKILL on the same socket, and SIGTERM to the parent stops every worker and
    removes the socket file.
    """
    import os
    import signal
    import sys
    import time

    from headroom.proxy.models import ProxyConfig

    target = sock_dir / "h.sock"
    workspace = sock_dir / "ws"
    logs_dir = workspace / "logs"
    instance_key = ProxyConfig(uds=str(target)).instance_key
    env = dict(
        os.environ,
        HEADROOM_WORKSPACE_DIR=str(workspace),
        HEADROOM_LOG_LEVEL="DEBUG",
        DO_NOT_TRACK="1",
    )
    env.pop("HEADROOM_PROXY_CONFIG_JSON", None)
    # The proxy logs to stderr at INFO; a file never fills up and blocks it the way a pipe can.
    stderr_log = sock_dir / "stderr.log"
    with stderr_log.open("wb") as stderr:
        child = subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", _MULTI_WORKER_CHILD, str(target), str(_MULTI_WORKER_COUNT)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
        )
    try:
        workers = _wait_for_workers(child, target, logs_dir, instance_key, exclude=set())
        _wait_until_every_worker_answers(target, _worker_logs(logs_dir, instance_key), workers)

        bound = target.lstat()
        assert stat.S_IMODE(bound.st_mode) == 0o600
        assert _tcp_listeners({child.pid} | _descendants(child.pid)) == ""
        assert not list(logs_dir.glob(f"proxy-{ProxyConfig().port}*")), (
            "a worker ran as a TCP proxy on the default port"
        )

        killed = min(workers)
        os.kill(killed, signal.SIGKILL)
        survivors = workers - {killed}
        replacement = (
            _wait_for_workers(child, target, logs_dir, instance_key, exclude={killed}) - survivors
        )
        assert len(replacement) == 1
        _wait_until_every_worker_answers(
            target, _worker_logs(logs_dir, instance_key), survivors | replacement
        )

        restarted = target.lstat()
        assert (restarted.st_dev, restarted.st_ino) == (bound.st_dev, bound.st_ino)
        assert stat.S_IMODE(restarted.st_mode) == 0o600
        tree = {child.pid} | _descendants(child.pid)
        assert _tcp_listeners(tree) == ""

        child.send_signal(signal.SIGTERM)
        returncode = child.wait(timeout=_MULTI_WORKER_DEADLINE_SECS)
    finally:
        if child.poll() is None:
            _kill_tree(child)

    # uvicorn's multi-worker supervisor returns normally after SIGTERM rather than
    # re-raising it as a single uvicorn server does, over TCP as well as over a socket.
    assert returncode == 0, stderr_log.read_text()
    assert not target.exists(), "the socket file must not outlive the proxy"
    deadline = time.monotonic() + _MULTI_WORKER_DEADLINE_SECS
    while live := {pid for pid in tree - {child.pid} if _alive(pid)}:
        assert time.monotonic() < deadline, f"workers outlived the parent: {live}"
        time.sleep(0.2)


def _kill_tree(child: subprocess.Popen[bytes]) -> None:
    """Stop *child* and every process under it.

    uvicorn's workers outlive a supervisor killed with SIGKILL and keep serving the socket, so
    killing only the parent would leak them. The supervisor is stopped first so it cannot
    replace a worker while the workers are killed.
    """
    import os
    import signal

    os.kill(child.pid, signal.SIGSTOP)
    for pid in _descendants(child.pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:  # it exited after the listing
            pass
    child.kill()
    child.wait()


def _alive(pid: int) -> bool:
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@requires_uds
@requires_core
@pytest.mark.parametrize("via_env", [False, True], ids=["config_flag", "env_var"])
def test_stateless_uds_startup_creates_no_log_directory_or_file(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch, via_env: bool
) -> None:
    """Stateless UDS startup must preserve main's no-log-directory guarantee."""
    from headroom import paths
    from headroom.proxy import server
    from headroom.proxy.models import ProxyConfig

    workspace = sock_dir / ("ws-env" if via_env else "ws-flag")
    uds_dir = sock_dir / ("uds-env" if via_env else "uds-flag")
    uds_dir.mkdir()
    target = uds_dir / "stateless.sock"
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(workspace))
    if via_env:
        monkeypatch.setenv("HEADROOM_STATELESS", "1")
    else:
        monkeypatch.delenv("HEADROOM_STATELESS", raising=False)
    paths.set_process_stateless(False)
    try:
        config = ProxyConfig(uds=str(target), stateless=not via_env)
        server.create_app(config)
        with patch("headroom.proxy.server._run_uvicorn"):
            server.run_server(config, print_banner=False)
    finally:
        paths.set_process_stateless(False)

    assert not (workspace / "logs").exists(), "stateless UDS startup must not create logs/"
    assert not list(workspace.rglob("proxy-*.log")), "stateless UDS startup must not write a log"
    assert list(uds_dir.iterdir()) == [], "stateless UDS shutdown must leave no lock or socket"


@requires_uds
@requires_core
def test_module_entry_point_reads_headroom_uds(sock_dir: Path) -> None:
    """HEADROOM_UDS reaches the module entry point too, not only `headroom proxy`."""
    import sys

    env = {**os.environ, "HEADROOM_UDS": str(sock_dir / "proxy.sock")}
    env.pop("HEADROOM_HOST", None)
    env.pop("HEADROOM_PORT", None)
    refused = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "headroom.proxy.server", "--port", "8798"],
        capture_output=True,
        text=True,
        env=env,
        timeout=_SIGTERM_STARTUP_DEADLINE_SECS,
    )
    assert refused.returncode == 2
    assert "HEADROOM_UDS cannot be combined with --port" in refused.stderr


def test_empty_headroom_uds_normalizes_to_none_and_blocks_settings_rehydration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty HEADROOM_UDS acts as unset while keeping settings.json from rehydrating a saved uds."""
    from headroom import settings_store
    from headroom.cli.main import main as root_cli
    from headroom.proxy.models import ProxyConfig

    cfg = ProxyConfig(uds="")
    assert cfg.uds is None
    assert cfg.instance_key == cfg.port

    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.delenv("HEADROOM_SETTINGS_PATH", raising=False)
    settings_store.save({"uds": str(tmp_path / "saved.sock")})

    seen: list[ProxyConfig] = []

    def fake_run_server(config: ProxyConfig, **_kwargs: object) -> None:
        seen.append(config)

    with (
        patch("headroom.proxy.server.run_server", fake_run_server),
        patch("headroom.cli.proxy.preflight_backend"),
        patch("headroom.cli.proxy._refuse_busy_port"),
        patch("headroom.cli.main.maybe_check_async", create=True),
    ):
        allowed = CliRunner().invoke(
            root_cli,
            ["proxy", "--port", "18799", "--no-telemetry"],
            env={"HEADROOM_UDS": "", "HEADROOM_WORKSPACE_DIR": str(tmp_path)},
        )
        assert allowed.exit_code == 0, allowed.output
        assert len(seen) == 1
        assert seen[0].uds is None
        assert seen[0].instance_key == 18799

        monkeypatch.delenv("HEADROOM_UDS", raising=False)
        refused = CliRunner().invoke(
            root_cli,
            ["proxy", "--port", "18799", "--no-telemetry"],
            env={"HEADROOM_WORKSPACE_DIR": str(tmp_path)},
        )
        assert refused.exit_code == 2, refused.output
        assert "cannot be combined with" in refused.output
        assert "--port" in refused.output


@requires_uds
@requires_core
def test_run_server_refuses_cc_switch_with_uds_before_binding(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_server refuses cc-switch + --uds before binding the socket or starting workers."""
    from headroom.proxy import server
    from headroom.proxy.models import ProxyConfig

    target = sock_dir / "cc-switch-unit.sock"
    monkeypatch.setenv("HEADROOM_CC_SWITCH_RECONCILE", "1")
    with (
        patch("headroom.proxy.uds.serving_uds") as mock_serving,
        patch("headroom.proxy.server._run_uvicorn") as mock_uvicorn,
    ):
        with pytest.raises(ValueError, match="HEADROOM_CC_SWITCH_RECONCILE"):
            server.run_server(ProxyConfig(uds=str(target)), workers=2, print_banner=False)
        mock_serving.assert_not_called()
        mock_uvicorn.assert_not_called()
    assert not target.exists()


@requires_uds
@requires_core
def test_module_entry_point_refuses_cc_switch_with_uds_and_workers(sock_dir: Path) -> None:
    """Multi-worker `python -m headroom.proxy.server --uds` exits promptly without binding."""
    import sys

    target = sock_dir / "cc-switch-mod.sock"
    env = {
        **os.environ,
        "HEADROOM_CC_SWITCH_RECONCILE": "1",
        "HEADROOM_OFFLINE": "1",
        "HEADROOM_HARD_WATCHDOG_SECS": "0",
    }
    env.pop("HEADROOM_UDS", None)
    env.pop("HEADROOM_HOST", None)
    env.pop("HEADROOM_PORT", None)
    refused = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "headroom.proxy.server", "--uds", str(target), "--workers", "2"],
        capture_output=True,
        text=True,
        env=env,
        timeout=_SIGTERM_STARTUP_DEADLINE_SECS,
    )
    assert refused.returncode == 1, refused.stderr
    assert "HEADROOM_CC_SWITCH_RECONCILE" in refused.stderr
    assert "Traceback" not in refused.stderr
    assert not target.exists()


@requires_uds
def test_prepare_relative_symlink_to_stale_socket_preserves_both_entries(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative symlink to a stale socket must be rejected without deleting its target."""
    from headroom.proxy.uds import validate_uds_path

    target = sock_dir / "target"
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(str(target))
    dead.close()
    assert target.exists()

    alias = sock_dir / "alias"
    os.symlink("target", alias)
    (sock_dir / "sub").mkdir()
    monkeypatch.chdir(sock_dir)

    for spelling in ("alias", "./alias", "sub/../alias"):
        for fn in (validate_uds_path, prepare_uds_path):
            with pytest.raises(UdsError, match="is not a socket"):
                fn(spelling)

    assert alias.is_symlink()
    assert os.readlink(alias) == "target"
    assert target.exists()
    assert stat.S_ISSOCK(target.lstat().st_mode)


@requires_core
def test_explicit_empty_or_whitespace_uds_is_a_usage_error_in_both_launchers() -> None:
    """Explicit empty or whitespace-only --uds fails with exit 2 in both CLI and module launchers."""
    import sys

    for args, env in (
        (["--uds", ""], {}),
        (["--uds", "   "], {}),
        (["--uds", "", "--host", "0.0.0.0"], {}),
        (["--uds", "   ", "--port", "8798"], {}),
        (["--uds", ""], {"HEADROOM_UDS": "/tmp/hr.sock"}),
    ):
        result = CliRunner().invoke(proxy_cmd, args, env=env)
        assert result.exit_code == 2, (args, env, result.output)
        assert "non-empty" in result.output

    base_env = {**os.environ, "HEADROOM_OFFLINE": "1", "HEADROOM_HARD_WATCHDOG_SECS": "0"}
    base_env.pop("HEADROOM_UDS", None)
    base_env.pop("HEADROOM_HOST", None)
    base_env.pop("HEADROOM_PORT", None)
    for args in (
        ["--uds", ""],
        ["--uds", "   "],
        ["--uds", "", "--host", "0.0.0.0"],
        ["--uds", "   ", "--port", "8798"],
    ):
        refused = subprocess.run(  # noqa: S603
            [sys.executable, "-m", "headroom.proxy.server", *args],
            capture_output=True,
            text=True,
            env=base_env,
            timeout=_SIGTERM_STARTUP_DEADLINE_SECS,
        )
        assert refused.returncode == 2, (args, refused.stderr)
        assert "non-empty" in refused.stderr
