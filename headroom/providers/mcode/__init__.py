"""MiniMax Code (MCode) provider helpers.

MCode is a desktop coding agent that reads its model providers from
``<data dir>/config.yaml``. Headroom integrates with it by adding a second
provider whose base URL points at the local proxy, so the user's own
provider is never modified.
"""

from __future__ import annotations

from .config import (
    BACKUP_SUFFIX,
    DEFAULT_SOURCE_PROVIDER,
    MCODE_PROVIDER_NAME,
    MCodeConfigError,
    derive_anthropic_upstream,
    find_provider_block,
    inject_mcode_provider_config,
    mcode_backup_path,
    mcode_config_path,
    mcode_data_dir,
    preview_mcode_provider_block,
    read_mcode_source_base_url,
    read_provider_base_url,
    render_provider_block,
    restore_mcode_provider_config,
    strip_provider_block,
)
from .hooks import (
    HOOK_MARKER,
    HOOK_TIMEOUT_SECONDS,
    MCodeHooksError,
    hooks_enabled,
    install_headroom_hooks,
    mcode_hooks_path,
    render_headroom_hooks,
    uninstall_headroom_hooks,
    validate_headroom_hooks,
)
from .keepalive import ensure_mcode_proxy
from .runtime import MCodeProxyTargets, build_proxy_targets, render_setup_lines

__all__ = [
    "BACKUP_SUFFIX",
    "DEFAULT_SOURCE_PROVIDER",
    "HOOK_MARKER",
    "HOOK_TIMEOUT_SECONDS",
    "MCODE_PROVIDER_NAME",
    "MCodeConfigError",
    "MCodeHooksError",
    "MCodeProxyTargets",
    "build_proxy_targets",
    "derive_anthropic_upstream",
    "ensure_mcode_proxy",
    "find_provider_block",
    "hooks_enabled",
    "inject_mcode_provider_config",
    "install_headroom_hooks",
    "mcode_backup_path",
    "mcode_config_path",
    "mcode_data_dir",
    "mcode_hooks_path",
    "preview_mcode_provider_block",
    "read_mcode_source_base_url",
    "read_provider_base_url",
    "render_headroom_hooks",
    "render_provider_block",
    "render_setup_lines",
    "restore_mcode_provider_config",
    "strip_provider_block",
    "uninstall_headroom_hooks",
    "validate_headroom_hooks",
]
