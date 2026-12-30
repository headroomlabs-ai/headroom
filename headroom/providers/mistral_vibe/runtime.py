"""Runtime helpers for Mistral Vibe integrations."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from headroom.providers.codex import proxy_base_url as codex_proxy_base_url
from headroom.proxy.project_context import with_project_prefix

# Vibe's persisted auth-mechanism values and the env vars/CI markers that
# decide whether an explicit shell MISTRAL_API_KEY overrides a persisted OIDC
# selection. Mirrors vibe/setup/auth/_auth_mechanism.py.
_AUTH_MECHANISM_FILE = "auth_mechanism.json"
_VIBE_AUTH_MECHANISM_ENV = "VIBE_AUTH_MECHANISM"
_VIBE_CLI_OIDC_ENABLED_ENV = "VIBE_CLI_OIDC_ENABLED"
_CI_ENV_VARS = (
    "CI",
    "GITHUB_ACTIONS",
    "BUILDKITE",
    "GITLAB_CI",
    "JENKINS_URL",
    "CIRCLECI",
    "TF_BUILD",
)
_FALSY_ENV_VALUES = frozenset({"", "0", "false"})


def _read_auth_mechanism_record(
    environ: Mapping[str, str], *, vibe_home: str | Path | None = None
) -> tuple[str, str, bool] | None:
    """Return ``(mechanism, source, ignore_shell_api_key)`` from Vibe's state.

    A missing, unreadable, malformed, or unknown file yields ``None``, matching
    Vibe's own tolerant reader.
    """
    home = vibe_home or environ.get("VIBE_HOME") or (Path.home() / ".vibe")
    path = Path(home).expanduser() / _AUTH_MECHANISM_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    mechanism = data.get("mechanism")
    if not isinstance(mechanism, str) or mechanism not in {"api_key", "oidc"}:
        return None
    source = data.get("source")
    source_value = source if isinstance(source, str) else "unknown"
    ignore_shell_api_key = data.get("ignore_shell_api_key") is True and mechanism == "oidc"
    return mechanism, source_value, ignore_shell_api_key


def _has_shell_api_key(environ: Mapping[str, str]) -> bool:
    value = environ.get("MISTRAL_API_KEY")
    return bool(value and value.strip())


def _is_ci_environment(environ: Mapping[str, str]) -> bool:
    for name in _CI_ENV_VARS:
        value = environ.get(name)
        if value is not None and value.strip().lower() not in _FALSY_ENV_VALUES:
            return True
    return False


def _oidc_enabled(environ: Mapping[str, str]) -> bool:
    return environ.get(_VIBE_CLI_OIDC_ENABLED_ENV, "").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _args_before_separator(args: Sequence[str]) -> list[str]:
    """Return Vibe option tokens, stopping at clap's ``--`` positional marker."""
    options: list[str] = []
    for arg in args:
        if arg == "--":
            break
        options.append(arg)
    return options


def vibe_args_request_help_or_version(args: Sequence[str]) -> bool:
    """Whether Vibe will print help/version and exit before authenticating."""
    return any(arg in {"-h", "--help", "-v", "--version"} for arg in _args_before_separator(args))


def vibe_args_are_programmatic(args: Sequence[str]) -> bool:
    """Whether the args select Vibe's headless (``programmatic``) entrypoint.

    Vibe's Rust CLI enters programmatic mode for ``-p``/``--prompt`` and
    ``--prompt-file``; that entrypoint resolves auth without the interactive
    ``ignore_shell_api_key`` exception.
    """
    for arg in _args_before_separator(args):
        if arg in {"-p", "--prompt", "--prompt-file"}:
            return True
        if arg.startswith(("--prompt=", "--prompt-file=")):
            return True
        if arg.startswith("-p") and len(arg) > 2:
            return True
    return False


def vibe_uses_oidc_auth(
    environ: Mapping[str, str] | None = None,
    *,
    vibe_home: str | Path | None = None,
    programmatic: bool = False,
) -> bool:
    """Whether Mistral Vibe's effective CLI auth is OIDC sign-in.

    Mirrors the precedence in ``resolve_cli_auth_mechanism``: an explicit
    ``VIBE_AUTH_MECHANISM=api_key`` override wins; an explicit shell
    ``MISTRAL_API_KEY`` overrides persisted OIDC unless Vibe records an explicit
    OIDC choice with ``ignore_shell_api_key`` (in a non-CI interactive run,
    not a headless ``programmatic`` run, with CLI OIDC enabled); otherwise a
    persisted mechanism decides. With no persisted choice, this returns
    ``False`` rather than guessing from Vibe's keyring-backed legacy inference.
    """
    env = os.environ if environ is None else environ
    override = env.get(_VIBE_AUTH_MECHANISM_ENV)
    if override is not None and override.strip().lower() == "api_key":
        return False

    persisted = _read_auth_mechanism_record(env, vibe_home=vibe_home)
    if _has_shell_api_key(env):
        if (
            persisted is not None
            and persisted[0] == "oidc"
            and persisted[1] == "explicit"
            and persisted[2]
            and _oidc_enabled(env)
            and not programmatic
            and not _is_ci_environment(env)
        ):
            return True
        return False
    if persisted is None:
        return False
    return persisted[0] == "oidc"


def build_launch_env(
    port: int,
    environ: Mapping[str, str] | None = None,
    project: str | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Build environment variables for Mistral Vibe through the local proxy.

    Mistral Vibe uses a provider configuration system with `api_base` field.
    It supports overriding providers via the `VIBE_PROVIDERS` environment variable
    as a JSON array. When routing through Headroom, we set the mistral provider's
    `api_base` to the local proxy URL. The proxy will then forward requests to
    the actual Mistral API.

    ``project`` (the wrap launch directory) is encoded as a ``/p/<name>``
    base-URL prefix because Vibe cannot send custom headers; the proxy
    strips it and attributes savings per project.
    """
    env = dict(environ or os.environ)
    # NOTE: With a persistent Headroom deployment (`headroom install`), the proxy
    # process captures its environment at startup. Vibe reads `MISTRAL_API_KEY`
    # from its own process environment (via `api_key_env_var` below), so if the
    # token changes you may need to restart the Vibe process (and, for persistent
    # installs, the proxy) to pick up the new value.
    base_url = with_project_prefix(codex_proxy_base_url(port), project)

    # Build the providers JSON with mistral provider pointing to Headroom proxy
    # We need to override the default mistral provider's api_base
    providers = [
        {
            "name": "mistral",
            "api_base": base_url,
            "api_key_env_var": "MISTRAL_API_KEY",
            "browser_auth_base_url": "https://console.mistral.ai",
            "browser_auth_api_base_url": "https://console.mistral.ai/api",
            "backend": "mistral",
        }
    ]

    providers_json = json.dumps(providers)
    env["VIBE_PROVIDERS"] = providers_json

    return env, [f"VIBE_PROVIDERS={providers_json}"]
