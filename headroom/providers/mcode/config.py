"""MiniMax Code (MCode) provider configuration helpers.

MCode keeps its model providers in `<data dir>/config.yaml` under a
top-level `provider:` mapping, one nested block per provider::

    provider:
      minimax:
        name: MiniMax
        npm: '@ai-sdk/anthropic'
        options:
          apiKey: ...
          baseURL: https://.../v1
        models:
          MiniMax-M3:
            ...

The Headroom integration never edits an existing provider. It copies the
user's provider block under a new key and repoints only `options.baseURL`
at the local proxy, so the original provider stays exactly as the user left
it and switching back is a model-picker click.

Every edit is a targeted text edit rather than a YAML round-trip: PyYAML
rewrites the whole document and drops comments and key order, and this file
belongs to the user, not to Headroom.

Two rules keep the text edits safe on a file the user owns:

* A YAML comment carries no structure, so it never closes the `provider:`
  mapping and never ends a provider block. A comment in the middle of a
  provider block must not cut the block in half, or the copy would lose the
  user's `models:` map and the models would end up under the wrong
  provider.
* The block Headroom adds carries a marker comment. A provider that uses the
  same key but has no marker belongs to the user, so it is never replaced.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from headroom import fsutil

# Provider key Headroom adds to the MCode configuration.
MCODE_PROVIDER_NAME = "minimax-headroom"

# Provider key the copy is taken from when the caller does not name one.
DEFAULT_SOURCE_PROVIDER = "minimax"

# Suffix of the one-time backup taken before the first edit.
BACKUP_SUFFIX = ".headroom-backup"

# Environment variable that overrides the MCode data directory.
DATA_DIR_ENV = "MINIMAX_DATA_DIR"

# Marker written into the provider block Headroom adds. It tells a later run
# that the block is ours (replace it) and that it is not (leave it alone).
HEADROOM_MARKER = "# Added by Headroom -- remove with: headroom unwrap mcode"

# Option keys whose values are masked in the dry-run preview.
SECRET_OPTION_KEYS = frozenset(
    {
        "apikey",
        "api_key",
        "token",
        "accesstoken",
        "access_token",
        "refreshtoken",
        "refresh_token",
        "secret",
        "password",
        "authorization",
    }
)

# Placeholder shown instead of a secret value in the preview.
REDACTED = "***redacted***"


class MCodeConfigError(RuntimeError):
    """Raised when the MCode configuration cannot be read or patched."""


def mcode_data_dir(data_dir: Path | None = None) -> Path:
    """Resolve the MCode data directory.

    `MINIMAX_DATA_DIR` wins over the default so a profile-scoped data
    directory (`<data dir>-<profile>`) can be selected explicitly.
    """
    if data_dir is not None:
        return Path(data_dir)
    env = os.environ.get(DATA_DIR_ENV)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".minimax"


def mcode_config_path(data_dir: Path | None = None) -> Path:
    """Path of the MCode configuration file."""
    return mcode_data_dir(data_dir) / "config.yaml"


def mcode_backup_path(data_dir: Path | None = None) -> Path:
    """Path of the one-time backup taken before the first edit."""
    return mcode_config_path(data_dir).with_name(mcode_config_path(data_dir).name + BACKUP_SUFFIX)


def derive_anthropic_upstream(base_url: str) -> str:
    """Return the upstream base URL the proxy should forward to.

    MCode's Anthropic provider appends `/messages` to `options.baseURL`,
    so the provider's base URL ends in `/v1`. The proxy appends
    `/v1/messages` to its `--anthropic-api-url`. One trailing `/v1`
    is therefore removed from the provider base URL to keep the upstream
    path identical to the one MCode uses today.
    """
    trimmed = base_url.strip().rstrip("/")
    if trimmed.endswith("/v1"):
        return trimmed[: -len("/v1")]
    return trimmed


def _is_comment(line: str) -> bool:
    """True when the line is a YAML comment.

    Comments are ignored by the YAML parser, so they carry no structure: a
    comment neither opens nor closes a mapping.
    """
    return line.lstrip().startswith("#")


def _indent_of(line: str) -> int:
    """Number of leading spaces of the line."""
    return len(line) - len(line.lstrip(" "))


def _strip_trailing_comment(text: str) -> str:
    """Drop a trailing YAML comment from a stripped line.

    Only a `#` that starts a token (preceded by whitespace) opens a
    comment, so a URL fragment or a quoted `#` survives.
    """
    for marker in (" #", "\t#"):
        if marker in text:
            return text.split(marker, 1)[0].strip()
    return text


def _provider_key_from_line(line: str) -> str | None:
    """Return the provider key of a `key:` line, or `None`.

    Only a key at indent 2 is a provider child of the top-level
    `provider:` mapping.
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if _indent_of(line) != 2:
        return None
    head = _strip_trailing_comment(stripped)
    if not head.endswith(":"):
        return None
    key = head[:-1].strip()
    if not key or " " in key:
        return None
    return key


def _next_content_index(lines: list[str], start: int, end: int) -> int | None:
    """Index of the next line that is neither blank nor a comment."""
    for index in range(start, end):
        line = lines[index]
        if not line.strip() or _is_comment(line):
            continue
        return index
    return None


def _provider_children_span(lines: list[str]) -> tuple[int, int] | None:
    """Return the line span of the children of the top-level `provider:`.

    The span is `(start, end)` over `lines`; `start` is the first child
    line and `end` is the first line that leaves the mapping. `None` when
    the file has no `provider:` mapping.
    """
    start: int | None = None
    for index, line in enumerate(lines):
        if line.rstrip() == "provider:":
            start = index
            break
    if start is None:
        return None
    end = len(lines)
    for index in range(start + 1, len(lines)):
        line = lines[index]
        if not line.strip():
            continue
        if _is_comment(line):
            # A comment does not close the mapping: YAML ignores it, so the
            # next indented line still belongs to `provider:`.
            continue
        if not line[:1].isspace():
            end = index
            break
    return (start + 1, end)


def find_provider_block(text: str, provider: str) -> tuple[int, int] | None:
    """Locate a provider block in an MCode configuration.

    Returns the `(start, end)` line span of the block over
    `text.splitlines(keepends=True)`, end exclusive, or `None` when the
    provider is absent.
    """
    lines = text.splitlines(keepends=True)
    span = _provider_children_span(lines)
    if span is None:
        return None
    start, end = span
    for index in range(start, end):
        if _provider_key_from_line(lines[index]) != provider:
            continue
        stop = index + 1
        while stop < end:
            candidate = lines[stop]
            if not candidate.strip():
                stop += 1
                continue
            if _is_comment(candidate):
                # A comment inside the block belongs to it, so the block is
                # not cut in half. A comment in front of the next section
                # ends it: the next real line decides which one it is.
                following = _next_content_index(lines, stop + 1, end)
                if following is not None and _indent_of(lines[following]) > 2:
                    stop += 1
                    continue
                break
            if _indent_of(candidate) <= 2:
                break
            stop += 1
        return (index, stop)
    return None


def _extract_base_url(block: str) -> str | None:
    """Return the `baseURL` value inside a single provider block."""
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped.startswith("baseURL:"):
            continue
        value = stripped[len("baseURL:") :].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        return value
    return None


def read_provider_base_url(text: str, provider: str) -> str | None:
    """Return the `options.baseURL` of a provider, or `None`."""
    span = find_provider_block(text, provider)
    if span is None:
        return None
    lines = text.splitlines(keepends=True)
    start, end = span
    return _extract_base_url("".join(lines[start:end]))


def strip_provider_block(text: str, provider: str) -> str:
    """Remove a provider block, leaving every other byte untouched."""
    span = find_provider_block(text, provider)
    if span is None:
        return text
    lines = text.splitlines(keepends=True)
    start, end = span
    del lines[start:end]
    return "".join(lines)


def render_provider_block(source_block: str, new_provider: str, base_url: str) -> str:
    """Copy a provider block under a new key and repoint its base URL.

    Only two lines change: the key line becomes `new_provider` and the
    `baseURL` line inside `options` becomes `base_url`. Everything
    else -- the model map, capabilities, variants -- is copied verbatim,
    because MCode builds its model picker from the provider's `models`
    mapping and a provider without models offers nothing to select.

    A marker comment is added as the first child of the new block so a later
    run can tell a Headroom block from a provider the user wrote under the
    same name.
    """
    lines = source_block.splitlines(keepends=True)
    if not lines:
        raise MCodeConfigError("provider block is empty")
    rendered: list[str] = []
    renamed = False
    repointed = False
    for line in lines:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))
        if not renamed and indent == 2 and stripped.endswith(":") and not stripped.startswith("#"):
            rendered.append(f"  {new_provider}:\n")
            rendered.append(f"    {HEADROOM_MARKER}\n")
            renamed = True
            continue
        if not repointed and stripped.startswith("baseURL:"):
            newline = "\n" if line.endswith("\n") else ""
            rendered.append(f"{' ' * indent}baseURL: {base_url}{newline}")
            repointed = True
            continue
        rendered.append(line)
    if not renamed:
        raise MCodeConfigError("provider block has no provider key line")
    if not repointed:
        raise MCodeConfigError("provider block has no options.baseURL line")
    return "".join(rendered)


def redact_secrets(block: str) -> str:
    """Mask secret option values in a provider block.

    A dry run prints the block on the terminal, where it ends up in scroll
    back and in CI logs. The keys stay visible so the preview still shows
    the shape of the block, only the values are masked.
    """
    masked: list[str] = []
    for line in block.splitlines(keepends=True):
        stripped = line.strip()
        key, separator, _value = stripped.partition(":")
        if separator and key.strip().lower() in SECRET_OPTION_KEYS:
            indent = " " * _indent_of(line)
            newline = "\n" if line.endswith("\n") else ""
            masked.append(f"{indent}{key.strip()}: {REDACTED}{newline}")
            continue
        masked.append(line)
    return "".join(masked)


def _read_config(config_path: Path) -> str:
    if not config_path.exists():
        raise MCodeConfigError(f"MCode config not found: {config_path}")
    return fsutil.read_text(config_path, default="")


def inject_mcode_provider_config(
    port: int,
    source_provider: str = DEFAULT_SOURCE_PROVIDER,
    data_dir: Path | None = None,
) -> Path:
    """Add the proxy-backed provider to the MCode configuration.

    The user's provider is copied under :data:`MCODE_PROVIDER_NAME` with its
    `options.baseURL` pointing at the local proxy. The operation is
    idempotent: running it again replaces the block instead of adding a
    second one. A provider the user wrote under the same name is never
    replaced -- it is refused with an error instead.

    A one-time backup of the original file is kept next to it so a broken
    configuration can be recovered by hand.
    """
    config_path = mcode_config_path(data_dir)
    backup_path = mcode_backup_path(data_dir)
    text = _read_config(config_path)

    existing = find_provider_block(text, MCODE_PROVIDER_NAME)
    if existing is not None:
        lines = text.splitlines(keepends=True)
        existing_block = "".join(lines[existing[0] : existing[1]])
        if HEADROOM_MARKER not in existing_block:
            raise MCodeConfigError(
                f"provider '{MCODE_PROVIDER_NAME}' already exists in {config_path} and was not "
                "added by Headroom; rename it or remove it before running headroom wrap mcode"
            )
        text = strip_provider_block(text, MCODE_PROVIDER_NAME)

    if config_path.exists() and not backup_path.exists():
        shutil.copy2(config_path, backup_path)

    lines = text.splitlines(keepends=True)
    span = find_provider_block(text, source_provider)
    if span is None:
        raise MCodeConfigError(
            f"provider '{source_provider}' not found in {config_path}; "
            "pass --provider with the provider key to copy from"
        )
    start, end = span
    source_block = "".join(lines[start:end])
    if _extract_base_url(source_block) is None:
        raise MCodeConfigError(
            f"provider '{source_provider}' has no options.baseURL in {config_path}"
        )
    new_block = render_provider_block(
        source_block,
        MCODE_PROVIDER_NAME,
        f"http://127.0.0.1:{port}/v1",
    )

    children = _provider_children_span(lines)
    insert_at = children[1] if children else len(lines)
    new_lines = new_block.splitlines(keepends=True)
    if new_lines and not new_lines[-1].endswith("\n"):
        new_lines[-1] += "\n"
    if insert_at > 0 and not lines[insert_at - 1].endswith("\n"):
        # The line before the insertion point has no newline of its own, so
        # the new block would be glued onto it and break the YAML.
        lines[insert_at - 1] += "\n"
    lines[insert_at:insert_at] = new_lines
    fsutil.write_text(config_path, "".join(lines))
    return config_path


def preview_mcode_provider_block(
    port: int,
    source_provider: str = DEFAULT_SOURCE_PROVIDER,
    data_dir: Path | None = None,
) -> str:
    """Return the provider block `inject_mcode_provider_config` would write.

    Nothing is written, so this is safe to call before the user commits to
    the change. Secret option values are masked: the preview is meant to be
    read on a terminal, not to be pasted into a bug report.
    """
    config_path = mcode_config_path(data_dir)
    text = strip_provider_block(_read_config(config_path), MCODE_PROVIDER_NAME)
    lines = text.splitlines(keepends=True)
    span = find_provider_block(text, source_provider)
    if span is None:
        raise MCodeConfigError(
            f"provider '{source_provider}' not found in {config_path}; "
            "pass --provider with the provider key to copy from"
        )
    start, end = span
    source_block = "".join(lines[start:end])
    if _extract_base_url(source_block) is None:
        raise MCodeConfigError(
            f"provider '{source_provider}' has no options.baseURL in {config_path}"
        )
    block = render_provider_block(
        source_block,
        MCODE_PROVIDER_NAME,
        f"http://127.0.0.1:{port}/v1",
    )
    return redact_secrets(block)


def restore_mcode_provider_config(data_dir: Path | None = None) -> tuple[str, Path]:
    """Remove the proxy-backed provider from the MCode configuration.

    Only Headroom's own block is removed, so every change the user made
    after `headroom wrap mcode` survives the uninstall. The pre-wrap
    backup is only used when the configuration file is gone.

    Returns the action taken (`restored`, `cleaned` or `noop`) and the
    configuration path.
    """
    config_path = mcode_config_path(data_dir)
    backup_path = mcode_backup_path(data_dir)
    if not config_path.exists():
        if backup_path.exists():
            shutil.copy2(backup_path, config_path)
            backup_path.unlink()
            return "restored", config_path
        return "noop", config_path
    text = fsutil.read_text(config_path, default="")
    cleaned = strip_provider_block(text, MCODE_PROVIDER_NAME)
    if cleaned != text:
        fsutil.write_text(config_path, cleaned)
        return "cleaned", config_path
    return "noop", config_path


def read_mcode_source_base_url(
    source_provider: str = DEFAULT_SOURCE_PROVIDER,
    data_dir: Path | None = None,
) -> str | None:
    """Return the base URL of the provider the copy is taken from."""
    config_path = mcode_config_path(data_dir)
    if not config_path.exists():
        return None
    return read_provider_base_url(fsutil.read_text(config_path, default=""), source_provider)
