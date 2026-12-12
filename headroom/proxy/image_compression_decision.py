"""``ImageCompressionDecision``: canonical "should this request have
images compressed?" gate.

Mirror of :class:`CompressionDecision` (text compression) and
:class:`MemoryDecision`. Pre-this-PR image compression was gated at
two sites (``openai.py:1203``, ``anthropic.py:868``) by inline
conjunctions. Both already checked ``_bypass`` (no drift bug like
the text-compression Gemini bypass-misses) — but consolidating into
a value type still pays off:

* Locks the contract via tests so a future site can't drift
* ``apply_to_tags()`` surfaces ``image_skip_reason`` to
  :class:`RequestOutcome.tags` for dashboard slicing
* Rust-portable shape, same as the other decision types

Precedence (highest first):

  1. ``bypass_header``           — user's explicit opt-out
  2. ``compression_disabled``    — proxy-wide ``config.optimize=False``
                                   (``--no-optimize`` or a runtime pause)
  3. ``image_optimize_disabled`` — operator ``config.image_optimize=False``
  4. ``image_not_selected``      — a ``--compressor`` selection without ``image``
  5. ``no_messages``             — empty / missing messages
  6. otherwise → ``should_compress=True``

``image_optimize`` is independent of text compression: operators can keep
text on and turn images off. The proxy-wide ``optimize`` switch stops both.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from headroom.proxy.image_compression_policy import (
    apply_image_skip_reason,
    decide_image_compression,
    image_compressor_selected,
)


@dataclass(frozen=True)
class ImageCompressionDecision:
    """Immutable, value-equal snapshot of the image-compression gate.

    Construction policy: use :meth:`decide`. Direct construction is
    allowed for tests but unusual — handlers always go through
    ``decide``. The constituent observability booleans
    (``bypass_header_set`` etc.) MUST match the inputs ``decide`` saw;
    the factory enforces that invariant, and the dataclass being
    frozen means downstream code can't violate it.
    """

    should_compress: bool
    # When ``should_compress`` is False, the canonical reason surfaced
    # in ``RequestOutcome.tags["image_skip_reason"]`` so the dashboard
    # can slice image-skipped traffic by cause. One of:
    #   * "bypass_header"           — user set x-headroom-bypass/mode
    #   * "compression_disabled"    — config.optimize off (paused proxy)
    #   * "image_optimize_disabled" — operator config off
    #   * "image_not_selected"      — compressor selection leaves out image
    #   * "no_messages"             — empty / missing messages
    # When ``should_compress`` is True, this is None.
    passthrough_reason: str | None

    # Observability: every constituent boolean exposed so debug tools
    # answer "what did the decision see?" without re-running it.
    bypass_header_set: bool
    image_optimize_enabled: bool
    image_selected: bool
    has_messages: bool
    config_optimize_enabled: bool = True

    @classmethod
    def decide(
        cls,
        *,
        headers: Any,
        config: Any,
        messages: Sequence[Any] | None,
    ) -> ImageCompressionDecision:
        """Compute the canonical image-compression decision.

        Parameters
        ----------
        headers
            Inbound request headers. Accepts any object with a
            ``.get(key)`` method (dict, starlette Headers, mapping).
            Bypass detected via ``_headroom_bypass_enabled``.
        config
            ``HeadroomConfig``-shaped object; only ``optimize``,
            ``image_optimize`` and ``compressors`` are read. A config without
            ``optimize`` counts as enabled. The selection is read here rather
            than folded into ``image_optimize`` so the operator's setting is
            never overwritten (#4613).
        messages
            Request messages. ``None`` and ``[]`` are equivalent.
        """
        decision = decide_image_compression(
            headers=headers,
            image_optimize_enabled=bool(getattr(config, "image_optimize", False)),
            has_messages=bool(messages),
            image_selected=image_compressor_selected(getattr(config, "compressors", None)),
            config_optimize_enabled=bool(getattr(config, "optimize", True)),
        )

        return cls(
            should_compress=decision.should_compress,
            passthrough_reason=decision.passthrough_reason,
            bypass_header_set=decision.bypass_header_set,
            image_optimize_enabled=decision.image_optimize_enabled,
            image_selected=decision.image_selected,
            has_messages=decision.has_messages,
            config_optimize_enabled=decision.config_optimize_enabled,
        )

    def apply_to_tags(self, tags: dict[str, str]) -> None:
        """Stamp the skip reason into a tags dict for dashboard slicing.

        Mutates ``tags`` in place. No-op when ``should_compress=True``
        — absence vs presence is the signal.

        Mirror of :meth:`CompressionDecision.apply_to_tags` and
        :meth:`MemoryDecision.apply_to_tags`. Multiple decision tags
        coexist in the same dict (``passthrough_reason``,
        ``memory_skip_reason``, ``image_skip_reason``) for full
        dashboard slicing.
        """
        apply_image_skip_reason(tags, self.passthrough_reason)
