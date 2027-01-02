"""State the MCode keep-alive hook needs to restart the proxy.

`headroom wrap mcode` points the MCode provider at a local proxy. When that
proxy is gone the provider points at a dead port, so the keep-alive hook has
to be able to start a replacement. The upstream URL cannot be recovered from
the MCode config -- the Headroom provider block only carries the proxy URL
-- so the wrap command records it here, next to the MCode config.

The file holds no credentials: the upstream is a base URL and the proxy
still reads the API key from the request MCode sends. It also records the
features the proxy was started with, so a restarted proxy behaves like the
one it replaces, and the process id of a proxy the hook started, so the
uninstall can stop it again.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from headroom.providers.mcode.config import mcode_data_dir

# Name of the state file inside the MCode data directory.
MCODE_STATE_FILENAME = "headroom-mcode.json"


@dataclass(frozen=True, slots=True)
class MCodeProxyState:
    """What the keep-alive hook needs to bring the proxy back."""

    # Port the proxy listens on.
    port: int
    # Upstream the proxy forwards to.
    upstream: str
    # MCode provider the proxy-backed provider was copied from.
    provider: str
    # Whether the proxy runs with persistent memory.
    memory: bool = False
    # Whether the proxy learns from live traffic.
    learn: bool = False
    # Process id of a proxy the keep-alive hook started, if any.
    pid: int | None = None
    # Directory the proxy was launched in. The proxy resolves its memory
    # database under its working directory, so a replacement has to run in
    # the same one to see the memories that were saved.
    cwd: str = ""


def mcode_state_path(data_dir: Path | None = None) -> Path:
    """Path of the MCode proxy state file."""
    return mcode_data_dir(data_dir) / MCODE_STATE_FILENAME


def write_mcode_state(
    *,
    port: int,
    upstream: str,
    provider: str,
    memory: bool = False,
    learn: bool = False,
    pid: int | None = None,
    cwd: str = "",
    data_dir: Path | None = None,
) -> Path:
    """Record the proxy the MCode provider points at."""
    path = mcode_state_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "port": port,
        "upstream": upstream,
        "provider": provider,
        "memory": memory,
        "learn": learn,
    }
    if pid is not None:
        payload["pid"] = pid
    if cwd:
        payload["cwd"] = cwd
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o600)
    return path


def read_mcode_state(data_dir: Path | None = None) -> MCodeProxyState | None:
    """Read the recorded proxy state, or `None` when there is none."""
    path = mcode_state_path(data_dir)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    port = payload.get("port")
    upstream = payload.get("upstream")
    provider = payload.get("provider")
    if not isinstance(port, int) or not isinstance(upstream, str) or not upstream:
        return None
    if not isinstance(provider, str):
        provider = ""
    pid = payload.get("pid")
    if not isinstance(pid, int):
        pid = None
    cwd = payload.get("cwd")
    if not isinstance(cwd, str):
        cwd = ""
    return MCodeProxyState(
        port=port,
        upstream=upstream,
        provider=provider,
        memory=bool(payload.get("memory")),
        learn=bool(payload.get("learn")),
        pid=pid,
        cwd=cwd,
    )


def remove_mcode_state(data_dir: Path | None = None) -> bool:
    """Delete the recorded proxy state. True when a file was removed."""
    path = mcode_state_path(data_dir)
    if not path.exists():
        return False
    path.unlink()
    return True
