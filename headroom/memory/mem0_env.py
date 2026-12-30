"""Resolve Mem0 model settings from environment variables.

Provides a single source of truth for ``HEADROOM_MEM0_*`` env vars so that
``Mem0Config`` (deprecated Mem0 backend), ``DirectMem0Config`` and the proxy
all pick up the same model names and embedding dimension. This lets a
deployment point the memory backends at an OpenAI-compatible gateway that
serves models under different names than the stock OpenAI defaults.

Supported environment variables:

- ``HEADROOM_MEM0_LLM_MODEL``        Model used for Mem0's fallback entity
                                      extraction. Default: ``gpt-4o-mini``.
- ``HEADROOM_MEM0_EMBEDDER_MODEL``   Embedding model for vector search.
                                      Default: ``text-embedding-3-small``.
- ``HEADROOM_MEM0_EMBEDDING_DIMS``   Expected embedding vector dimension for
                                      the Qdrant collection. Default: ``1536``.

Explicit constructor arguments always win over environment values; the env
vars only fill in defaults when the caller omits the argument on a dataclass
that uses ``field(default_factory=...)``.
"""

from __future__ import annotations

import hashlib
import os
import re

DEFAULT_MEM0_LLM_MODEL = "gpt-4o-mini"
DEFAULT_MEM0_EMBEDDER_MODEL = "text-embedding-3-small"
DEFAULT_MEM0_EMBEDDING_DIMS = 1536

MEM0_LLM_MODEL_ENV = "HEADROOM_MEM0_LLM_MODEL"
MEM0_EMBEDDER_MODEL_ENV = "HEADROOM_MEM0_EMBEDDER_MODEL"
MEM0_EMBEDDING_DIMS_ENV = "HEADROOM_MEM0_EMBEDDING_DIMS"


def _strip_env(name: str) -> str | None:
    """Return the trimmed env var value, or ``None`` if unset/empty."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def mem0_env_llm_model() -> str:
    """Return ``HEADROOM_MEM0_LLM_MODEL`` or the ``gpt-4o-mini`` default."""
    return _strip_env(MEM0_LLM_MODEL_ENV) or DEFAULT_MEM0_LLM_MODEL


def mem0_env_embedder_model() -> str:
    """Return ``HEADROOM_MEM0_EMBEDDER_MODEL`` or the ``text-embedding-3-small`` default."""
    return _strip_env(MEM0_EMBEDDER_MODEL_ENV) or DEFAULT_MEM0_EMBEDDER_MODEL


def _parse_positive_dims(raw: str) -> int:
    try:
        dims = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{MEM0_EMBEDDING_DIMS_ENV}={raw!r} is not a valid positive integer"
        ) from exc
    if dims <= 0:
        raise ValueError(f"{MEM0_EMBEDDING_DIMS_ENV}={dims} must be greater than 0")
    return dims


def mem0_env_embedding_dims() -> int:
    """Return ``HEADROOM_MEM0_EMBEDDING_DIMS`` or the ``1536`` default.

    Non-integer and non-positive values raise ``ValueError`` so a misconfigured
    dimension is visible at startup rather than failing when Mem0 creates the
    Qdrant collection.
    """
    raw = _strip_env(MEM0_EMBEDDING_DIMS_ENV)
    if raw is None:
        return DEFAULT_MEM0_EMBEDDING_DIMS
    return _parse_positive_dims(raw)


def mem0_env_embedding_dims_or_none() -> int | None:
    """Return a valid ``HEADROOM_MEM0_EMBEDDING_DIMS`` value, else ``None``.

    ``None`` covers both "unset" and "invalid" so dataclasses constructed on
    paths that never touch Qdrant (disabled memory, local memory, cloud Mem0)
    do not raise. Passing the result through
    :func:`resolve_mem0_embedding_dims` re-reads the environment and rejects an
    invalid value once the Qdrant/Mem0 path is actually used.
    """
    raw = _strip_env(MEM0_EMBEDDING_DIMS_ENV)
    if raw is None:
        return None
    try:
        return _parse_positive_dims(raw)
    except ValueError:
        return None


def resolve_mem0_embedding_dims(value: int | None) -> int:
    """Resolve an explicit dimension override or the validated environment value."""
    if value is None:
        return mem0_env_embedding_dims()
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"embedding_dims must be a positive integer, got {value!r}")
    if value <= 0:
        raise ValueError(f"embedding_dims={value} must be greater than 0")
    return value


def mem0_collection_name(collection_name: str, embedder_model: str, embedding_dims: int) -> str:
    """Bind a Qdrant collection name to the embedding-model identity.

    The stock ``text-embedding-3-small`` / 1536 configuration keeps the base
    collection name so existing deployments keep their data. Any other embedder
    model or dimension maps deterministically to a suffixed collection, so a
    same-width model switch cannot mix incompatible vectors into an existing
    collection (Qdrant only checks vector length, not the model that produced
    it). Switching back reuses the original model's collection.
    """
    if (
        embedder_model == DEFAULT_MEM0_EMBEDDER_MODEL
        and embedding_dims == DEFAULT_MEM0_EMBEDDING_DIMS
    ):
        return collection_name
    slug = re.sub(r"[^a-z0-9]+", "_", embedder_model.lower()).strip("_")[:32] or "embedder"
    digest = hashlib.sha256(f"{embedder_model}\x00{embedding_dims}".encode()).hexdigest()[:8]
    return f"{collection_name}__{slug}_{embedding_dims}_{digest}"
