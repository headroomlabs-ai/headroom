"""Base transform interface for Headroom SDK."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from ..config import TransformResult
from ..log_safety import describe_exception, safe_id
from ..tokenizer import Tokenizer
from ..tokenizers.estimator import EstimatingTokenCounter

logger = logging.getLogger(__name__)


def persist_rust_ccr_entry(original: str, compressed: str, cache_key: str, *, source: str) -> bool:
    """Store a Rust-emitted CCR entry in the production ``CompressionStore``.

    The Rust search/diff/log compressors emit a retrieval marker but keep the
    original only in their in-memory test store. This writes it through to the
    long-lived Python store so the marker resolves. Failures are logged at
    warning level with ``source`` (the compressor name): a store hiccup must not
    break the response. Returns whether the store kept it; when it did not, the
    caller returns the input unchanged rather than a marker that points nowhere.
    """
    try:
        from ..cache.compression_store import get_compression_store
    except ImportError as e:
        logger.warning(
            "CCR store import failed (%s); cache_key %s won't persist: %s",
            source,
            cache_key,
            safe_id(e),
        )
        logger.debug("CCR store import failure detail: %s", describe_exception(e))
        return False
    try:
        store: Any = get_compression_store()
        # The Rust-emitted marker embeds MD5(original)[:24], but store() has
        # defaulted to SHA-256(original)[:24] since PR #395. Pass the marker's
        # key explicitly so retrieving the marker hash finds the entry (#816).
        store.store(original, compressed, explicit_hash=cache_key)
        return True
    except Exception as e:
        # Store backends can echo the payload in errors. The WARNING names only
        # the exception type; the DEBUG record has types and code locations, or
        # the full traceback (payload included) once HEADROOM_DEBUG_DUMP=full.
        logger.warning(
            "CCR store write failed (%s, %s); cache_key %s remains in-marker only",
            source,
            safe_id(e),
            cache_key,
        )
        logger.debug("CCR store write failure detail: %s", describe_exception(e))
        return False


_TOKEN_ESTIMATOR = EstimatingTokenCounter()


def saves_tokens(original: str, compressed: str) -> bool:
    """Whether ``compressed`` is smaller by the router's shared estimate."""
    return _TOKEN_ESTIMATOR.count_text(compressed) < _TOKEN_ESTIMATOR.count_text(original)


def rust_cut_retrievable(
    original: str, compressed: str, cache_key: str | None, *, enable_ccr: bool, source: str
) -> bool:
    """Whether a Rust compressor's ``compressed`` output may replace ``original``.

    Any change counts as a possible cut: a dropped line need not change a line
    or match count. A cut must carry a retrieval marker whose original the CCR
    store kept; otherwise the dropped content is lost for good. A marked
    output is persisted here (see :func:`persist_rust_ccr_entry`). An unmarked
    change is accepted only when CCR is off by configuration (the operator's
    no-marker mode). A change that saves no tokens (by the router's shared
    estimate) is refused before anything is stored. On ``False`` the caller
    returns the input unchanged.
    """
    if compressed != original and not saves_tokens(original, compressed):
        return False
    if cache_key is not None:
        return persist_rust_ccr_entry(original, compressed, cache_key, source=source)
    return compressed == original or not enable_ccr


class Transform(ABC):
    """Abstract base class for message transforms."""

    name: str = "base"

    @abstractmethod
    def apply(
        self,
        messages: list[dict[str, Any]],
        tokenizer: Tokenizer,
        **kwargs: Any,
    ) -> TransformResult:
        """
        Apply the transform to messages.

        Args:
            messages: List of message dicts to transform.
            tokenizer: Tokenizer for token counting.
            **kwargs: Additional transform-specific arguments.
                frozen_message_count: Number of leading messages in the
                    provider's prefix cache. Transforms should skip these
                    to avoid invalidating the cache.

        Returns:
            TransformResult with transformed messages and metadata.
        """
        pass

    def should_apply(
        self,
        messages: list[dict[str, Any]],
        tokenizer: Tokenizer,
        **kwargs: Any,
    ) -> bool:
        """
        Check if this transform should be applied.

        Default implementation always returns True.
        Override in subclasses for conditional application.

        Args:
            messages: List of message dicts.
            tokenizer: Tokenizer for token counting.
            **kwargs: Additional arguments.

        Returns:
            True if transform should be applied.
        """
        return True
