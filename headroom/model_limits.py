"""Operator-configured model settings (``HEADROOM_MODEL_LIMITS`` / ``models.json``).

The OpenAI section of that configuration holds context limits, pricing and
encodings. ``OpenAIProvider`` takes context limits and pricing from
:func:`load_openai_model_config`. The provider and the tokenizer registry both
take encodings from :func:`load_openai_encodings` and match a model against
them with :func:`configured_encoding`, so they cannot disagree about a model's
vocabulary. Both loaders read the same sources in the same order.

This lives here rather than in ``headroom.providers.openai`` because
``headroom.tokenizers`` sits below the providers and must not import them.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

from headroom import paths as _paths

logger = logging.getLogger(__name__)

_ENV_VAR = "HEADROOM_MODEL_LIMITS"


def _read_env_config(value: str) -> Any:
    """Parse ``HEADROOM_MODEL_LIMITS``: a path to a JSON file, else a JSON string."""
    if os.path.isfile(value):
        return _read_json_file(value)
    return json.loads(value)


def _read_json_file(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _models_config_file() -> Path | None:
    """The ``models.json`` to read, if any.

    Prefer the canonical config-dir location, then fall back to the legacy
    workspace-root location for backward compatibility.
    """
    config_file = _paths.models_config_path()
    if config_file.exists():
        return config_file
    legacy_models = _paths.workspace_dir() / "models.json"
    if legacy_models.exists():
        return legacy_models
    return None


def load_openai_model_config() -> dict[str, Any]:
    """Load custom model configuration from environment or config file.

    Checks (in order):
    1. HEADROOM_MODEL_LIMITS environment variable (JSON string or file path)
    2. ~/.headroom/models.json config file

    Returns:
        Dict with 'context_limits', 'pricing' and 'encodings' keys. Callers
        that need encodings use :func:`load_openai_encodings` instead, which
        does not depend on the other sections being well-formed.
    """
    config: dict[str, Any] = {"context_limits": {}, "pricing": {}, "encodings": {}}

    # Check environment variable
    env_config = os.environ.get(_ENV_VAR, "")
    if env_config:
        try:
            loaded = _read_env_config(env_config)

            if not isinstance(loaded, dict):
                raise ValueError(
                    f"HEADROOM_MODEL_LIMITS must be a JSON object, got {type(loaded).__name__}"
                )

            openai_config = loaded.get("openai", loaded)
            if "context_limits" in openai_config:
                config["context_limits"].update(openai_config["context_limits"])
            if "pricing" in openai_config:
                config["pricing"].update(openai_config["pricing"])
            if "encodings" in openai_config:
                config["encodings"].update(openai_config["encodings"])

            logger.debug("Loaded custom OpenAI model config from HEADROOM_MODEL_LIMITS")
        except (ValueError, OSError) as e:
            # ValueError covers json.JSONDecodeError (a subclass) and the
            # non-object guard above, so a malformed value warns and falls back
            # to defaults instead of crashing provider init.
            logger.warning(f"Failed to load HEADROOM_MODEL_LIMITS: {e}")

    # Check config file
    config_file = _models_config_file()
    if config_file is not None:
        try:
            loaded = _read_json_file(config_file)

            if not isinstance(loaded, dict):
                raise ValueError(f"{config_file} must contain a JSON object")

            openai_config = loaded.get("openai", {})
            if "context_limits" in openai_config:
                for model, limit in openai_config["context_limits"].items():
                    if model not in config["context_limits"]:
                        config["context_limits"][model] = limit
            if "pricing" in openai_config:
                for model, pricing in openai_config["pricing"].items():
                    if model not in config["pricing"]:
                        config["pricing"][model] = pricing
            if "encodings" in openai_config:
                for model, encoding in openai_config["encodings"].items():
                    if model not in config["encodings"]:
                        config["encodings"][model] = encoding

            logger.debug(f"Loaded custom OpenAI model config from {config_file}")
        except (ValueError, OSError) as e:
            logger.warning(f"Failed to load {config_file}: {e}")

    return config


def load_openai_encodings() -> dict[str, str]:
    """Load only the operator's model -> tiktoken encoding mapping.

    Reads the same sources in the same order as :func:`load_openai_model_config`
    (``HEADROOM_MODEL_LIMITS`` wins over ``models.json``) but looks at nothing
    except ``openai.encodings``. The tokenizer registry resolves every model's
    counter from this, so a malformed ``pricing`` or ``context_limits`` section
    must not change how Claude or Gemini are counted, and ``OpenAIProvider``
    uses it too, so the provider and the registry always agree on a model's
    encoding. Anything unusable (unreadable source, invalid JSON, non-object
    sections, non-string or empty encodings) is skipped with a warning; this
    never raises.

    Model names are matched case-insensitively (see :func:`configured_encoding`),
    so keys are returned lowercased. ``HEADROOM_MODEL_LIMITS`` still wins over
    ``models.json`` for the same name in any case; within one source, the later
    of two names differing only in case wins, as for a repeated JSON key.
    """
    return load_tokenizer_settings()[0]


def load_tokenizer_settings() -> tuple[dict[str, str], dict[str, str]]:
    """The operator's ``(encodings, tokenizer files)``, reading each source once.

    Encodings are ``openai.encodings`` (see :func:`load_openai_encodings`).
    Tokenizer files are the top-level ``tokenizers`` object: model name or
    prefix -> a ``tokenizer.json`` file or a model directory holding one (the
    directory a serving engine such as NVIDIA Dynamo or vLLM loads), e.g.
    ``{"tokenizers": {"prima/qwen3-coder": "/models/qwen3-coder"}}``. Both use
    the same precedence, lowercased keys and warn-and-skip handling. Paths come
    only from here, never from a request: a request's model name only selects
    among these entries (:func:`configured_tokenizer_file`).
    """
    encodings: dict[str, str] = {}
    files: dict[str, str] = {}
    # Sources in precedence order: HEADROOM_MODEL_LIMITS wins over models.json.
    for source, loaded, env_source in _config_sources():
        for merged, raw in (
            (encodings, _encodings_section(source, loaded, env_source)),
            (files, _section(source, loaded, "tokenizers")),
        ):
            for name, value in _string_entries(source, raw).items():
                merged.setdefault(name, value)
    return encodings, files


def configured_encoding(model: str, encodings: Mapping[str, str]) -> str | None:
    """The operator-configured tiktoken encoding for ``model``, if any.

    The one lookup ``OpenAIProvider`` and the tokenizer registry both use, so
    their matching cannot drift apart. Names match case-insensitively: the
    registry caches counters under the lowercased name, so ``GPT-4-GW`` and
    ``gpt-4-gw`` must resolve alike. An exact key wins, which keeps hand-built
    mappings (``OpenAITokenCounter(custom_encodings=...)``) working unchanged.
    """
    if model in encodings:
        return encodings[model]
    lowered = model.lower()
    for name, encoding in encodings.items():
        if name.lower() == lowered:
            return encoding
    return None


def configured_tokenizer_file(model: str, files: Mapping[str, str]) -> str | None:
    """The operator-configured tokenizer path for ``model``, if any.

    An exact (case-insensitive) name wins, then the longest key that ``model``
    starts with, so ``llama-4-`` can cover every Llama 4 deployment while a
    more specific entry still overrides it. ``files`` is the lowercased
    mapping from :func:`load_tokenizer_settings`.
    """
    lowered = model.lower()
    if lowered in files:
        return files[lowered]
    for prefix in sorted(files, key=len, reverse=True):
        if lowered.startswith(prefix):
            return files[prefix]
    return None


def _config_sources() -> list[tuple[str, dict[str, Any], bool]]:
    """``(source, parsed object, env_source)`` for each usable source, env first."""
    sources: list[tuple[str, Callable[[], Any], bool]] = []
    env_config = os.environ.get(_ENV_VAR, "")
    if env_config:
        sources.append((_ENV_VAR, partial(_read_env_config, env_config), True))
    try:
        config_file = _models_config_file()
    except Exception as e:
        # Path.exists() raises PermissionError on Python 3.11/3.12.
        logger.warning("Ignoring tokenizer settings from models.json: %s", e)
        config_file = None
    if config_file is not None:
        sources.append((str(config_file), partial(_read_json_file, config_file), False))

    usable = []
    for source, read, env_source in sources:
        loaded = _read_config_object(source, read)
        if loaded is not None:
            usable.append((source, loaded, env_source))
    return usable


def _read_config_object(source: str, read: Callable[[], Any]) -> dict[str, Any] | None:
    """One configuration source as a JSON object, or None (warned) if unusable."""
    try:
        loaded = read()
    except Exception as e:
        # Broad on purpose: besides ValueError/OSError, deeply nested JSON
        # raises RecursionError. Every model's counter depends on this read.
        logger.warning("Ignoring tokenizer settings from %s: %s", source, e)
        return None
    if not isinstance(loaded, dict):
        logger.warning(
            "Ignoring tokenizer settings from %s: expected a JSON object, got %s",
            source,
            type(loaded).__name__,
        )
        return None
    return loaded


def _encodings_section(source: str, loaded: dict[str, Any], env_source: bool) -> Any:
    """``openai.encodings``; ``HEADROOM_MODEL_LIMITS`` may hold the OpenAI
    section at the top level, ``models.json`` must nest it under ``"openai"``
    (the convention of :func:`load_openai_model_config`)."""
    section = loaded.get("openai", loaded if env_source else {})
    if not isinstance(section, dict):
        logger.warning(
            "Ignoring model encodings from %s: 'openai' must be an object, got %s",
            source,
            type(section).__name__,
        )
        return None
    return _section(source, section, "encodings")


def _section(source: str, parent: dict[str, Any], key: str) -> dict[str, Any] | None:
    """``parent[key]`` as an object (empty when absent), or None (warned) if it is not one."""
    raw = parent.get(key, {})
    if not isinstance(raw, dict):
        logger.warning(
            "Ignoring tokenizer settings from %s: '%s' must be an object, got %s",
            source,
            key,
            type(raw).__name__,
        )
        return None
    return raw


def _string_entries(source: str, raw: dict[str, Any] | None) -> dict[str, str]:
    """The valid ``name -> non-empty string`` entries of one section, keys lowercased.

    ``raw`` is None when the section was malformed (already warned). A blank
    name is skipped too: as a ``tokenizers`` prefix it would match every model.
    """
    if raw is None:
        return {}

    def valid(name: str, value: Any) -> bool:
        return bool(name.strip()) and isinstance(value, str) and bool(value.strip())

    entries = {name.lower(): value for name, value in raw.items() if valid(name, value)}
    skipped = sorted(repr(name) for name, value in raw.items() if not valid(name, value))
    if skipped:
        logger.warning(
            "Ignoring tokenizer settings from %s for %s: the value must be a non-empty string",
            source,
            ", ".join(skipped),
        )
    return entries
