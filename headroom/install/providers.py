"""Tool-target configuration for persistent deployments."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path

from headroom import fsutil
from headroom._subprocess import run
from headroom.providers.install_registry import (
    apply_provider_scope_mutations,
    revert_provider_scope_mutation,
)

from .models import ConfigScope, DeploymentManifest, ManagedMutation
from .paths import (
    unix_system_env_targets,
    unix_user_env_targets,
)

_ENV_MARKER_START = "# >>> headroom persistent env >>>"
_ENV_MARKER_END = "# <<< headroom persistent env <<<"
_ENV_PATTERN = re.compile(
    re.escape(_ENV_MARKER_START) + r".*?" + re.escape(_ENV_MARKER_END),
    re.DOTALL,
)


def _merge_marker_block(file_path: Path, block: str, pattern: re.Pattern[str], marker: str) -> str:
    if file_path.exists():
        existing = fsutil.read_text(file_path)
        if marker in existing:
            # A callable replacement: the block is literal text, not a template.
            return pattern.sub(lambda _match: block, existing)
        return existing.rstrip() + "\n\n" + block + "\n"
    return block + "\n"


def _env_block(values: dict[str, str]) -> str:
    lines = [_ENV_MARKER_START]
    for name, value in values.items():
        # shlex.quote so `$`, `"` and backticks reach the shell verbatim.
        lines.append(f"export {name}={shlex.quote(value)}")
    lines.append(_ENV_MARKER_END)
    return "\n".join(lines)


def _powershell_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _unix_scope_values(manifest: DeploymentManifest) -> dict[str, str]:
    merged = dict(manifest.base_env)
    for env_map in manifest.tool_envs.values():
        merged.update(env_map)
    return merged


def _apply_unix_env_scope(manifest: DeploymentManifest) -> list[ManagedMutation]:
    values = _unix_scope_values(manifest)
    block = _env_block(values)
    if manifest.scope == ConfigScope.USER.value:
        targets = unix_user_env_targets()
    else:
        targets = unix_system_env_targets()
    mutations: list[ManagedMutation] = []
    previous: list[tuple[Path, str | None]] = []
    try:
        for path in targets:
            path.parent.mkdir(parents=True, exist_ok=True)
            original = fsutil.read_text(path) if path.exists() else None
            merged = _merge_marker_block(path, block, _ENV_PATTERN, _ENV_MARKER_START)
            fsutil.write_text(path, merged)
            # write_text is atomic, so only completed writes need restoring.
            previous.append((path, original))
            mutations.append(ManagedMutation(target="env", kind="shell-block", path=str(path)))
    except Exception as exc:
        # Restore prior contents so a reapply keeps the existing routing.
        rollback_errors: list[str] = []
        for path, content in reversed(previous):
            try:
                if content is None:
                    path.unlink(missing_ok=True)
                else:
                    fsutil.write_text(path, content)
            except Exception as rollback_exc:
                rollback_errors.append(f"{path}: {rollback_exc}")
        if rollback_errors:
            raise RuntimeError(
                f"shell environment update failed: {exc}; "
                f"rollback failed: {'; '.join(rollback_errors)}"
            ) from exc
        raise
    return mutations


def _remove_unix_env_scope(mutations: list[ManagedMutation]) -> None:
    for mutation in mutations:
        if mutation.kind != "shell-block" or not mutation.path:
            continue
        path = Path(mutation.path)
        if not path.exists():
            continue
        content = fsutil.read_text(path)
        if _ENV_MARKER_START not in content:
            continue
        fsutil.write_text(path, _ENV_PATTERN.sub("", content).strip() + "\n")


def _apply_windows_env_scope(manifest: DeploymentManifest) -> list[ManagedMutation]:
    scope_name = "Machine" if manifest.scope == ConfigScope.SYSTEM.value else "User"
    merged = _unix_scope_values(manifest)
    mutations: list[ManagedMutation] = []
    try:
        for name, value in merged.items():
            previous = run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"$value = [Environment]::GetEnvironmentVariable({_powershell_literal(name)},{_powershell_literal(scope_name)}); "
                    "if ($null -eq $value) { '__HEADROOM_UNSET__' } else { $value }",
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            command = [
                "powershell",
                "-NoProfile",
                "-Command",
                f"[Environment]::SetEnvironmentVariable({_powershell_literal(name)},{_powershell_literal(value)},{_powershell_literal(scope_name)})",
            ]
            subprocess.run(command, check=True)
            mutations.append(
                ManagedMutation(
                    target="env",
                    kind="windows-env",
                    data={
                        "name": name,
                        "scope": scope_name,
                        "previous": None if previous == "__HEADROOM_UNSET__" else previous,
                    },
                )
            )
    except Exception:
        _remove_windows_env_scope(mutations)
        raise
    return mutations


def _remove_windows_env_scope(mutations: list[ManagedMutation]) -> None:
    for mutation in mutations:
        if mutation.kind != "windows-env":
            continue
        name = mutation.data.get("name")
        if not isinstance(name, str):
            raise ValueError("Windows environment mutation is missing a variable name")
        scope_name = mutation.data.get("scope", "User")
        if not isinstance(scope_name, str):
            raise ValueError("Windows environment mutation is missing a valid scope")
        previous = mutation.data.get("previous")
        if previous is None:
            value_literal = "$null"
        else:
            value_literal = _powershell_literal(previous)
        command = [
            "powershell",
            "-NoProfile",
            "-Command",
            f"[Environment]::SetEnvironmentVariable({_powershell_literal(name)},{value_literal},{_powershell_literal(scope_name)})",
        ]
        subprocess.run(command, check=True)


def apply_mutations(manifest: DeploymentManifest) -> list[ManagedMutation]:
    """Apply provider/user/system configuration for a deployment."""

    mutations: list[ManagedMutation] = []
    # Handlers resolve the file they manage from the deployment's own record,
    # not from the environment: a recovery or a supervised restart does not
    # carry the OPENCODE_CONFIG that installed the profile. Replacing the
    # records before they run would send them to the default file, so the
    # previous set stays visible until the new one is in place.
    previous_mutations = list(getattr(manifest, "mutations", None) or ())
    manifest.mutations = mutations
    manifest._prior_mutations = previous_mutations
    try:
        if manifest.scope in {ConfigScope.USER.value, ConfigScope.SYSTEM.value}:
            if os.name == "nt":
                mutations.extend(_apply_windows_env_scope(manifest))
            else:
                mutations.extend(_apply_unix_env_scope(manifest))
        # The registry already appends its records to manifest.mutations (this list).
        for mutation in apply_provider_scope_mutations(manifest):
            if not any(existing is mutation for existing in mutations):
                mutations.append(mutation)
        return mutations
    except Exception as exc:
        if mutations:
            try:
                revert_mutations(manifest, restore_backup=False)

            except Exception as rollback_exc:
                raise RuntimeError(
                    f"mutation application failed: {exc}; rollback failed: {rollback_exc}"
                ) from exc
            else:
                manifest.mutations = []
        raise
    finally:
        manifest._prior_mutations = []


def revert_mutations(
    manifest: DeploymentManifest,
    *,
    restore_backup: bool = True,
) -> None:
    """Undo the stored mutations for a deployment."""

    if manifest.scope in {ConfigScope.USER.value, ConfigScope.SYSTEM.value}:
        shell_mutations = [m for m in manifest.mutations if m.target == "env"]
        if os.name == "nt":
            _remove_windows_env_scope(shell_mutations)
        else:
            _remove_unix_env_scope(shell_mutations)

    for mutation in manifest.mutations:
        revert_provider_scope_mutation(manifest, mutation, restore_backup=restore_backup)
