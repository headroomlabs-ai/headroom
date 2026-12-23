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

import os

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


def mem0_env_embedding_dims() -> int:
    """Return ``HEADROOM_MEM0_EMBEDDING_DIMS`` or the ``1536`` default.

    Non-integer and non-positive values raise ``ValueError`` so a misconfigured
    dimension is visible at startup rather than failing when Mem0 creates the
    Qdrant collection.
    """
    raw = _strip_env(MEM0_EMBEDDING_DIMS_ENV)
    if raw is None:
        return DEFAULT_MEM0_EMBEDDING_DIMS
    try:
        dims = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{MEM0_EMBEDDING_DIMS_ENV}={raw!r} is not a valid positive integer"
        ) from exc
    if dims <= 0:
        raise ValueError(f"{MEM0_EMBEDDING_DIMS_ENV}={dims} must be greater than 0")
    return dims
