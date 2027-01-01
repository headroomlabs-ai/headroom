"""Smart JSON array crusher — Rust-backed via PyO3.

The Python implementation has been retired (Stage 3c.1b, 2026-04-27).
All array compression now goes through `headroom._core.SmartCrusher`
(built from `crates/headroom-py`). Byte-equality of the two
implementations was verified against 17 recorded fixtures
(`tests/parity/fixtures/smart_crusher/`) before the Python source was
removed; the Rust crate has its own coverage in `crates/headroom-core/`
(388 unit tests + property tests).

This module retains the public surface — `SmartCrusherConfig`,
`CrushResult`, `SmartCrusher`, `smart_crush_tool_output` — so existing
call sites keep working unchanged. The dataclasses are still pure
Python because callers use `asdict()`, `__dict__`, and dataclass
matching on them. Only the `SmartCrusher` class delegates to Rust.

The `headroom._core` extension is a hard import: there is no Python
fallback. Build it locally with `scripts/build_rust_extension.sh`
(wraps `maturin develop`) or install a prebuilt wheel.

# Functionality state (post-audit, 2026-04-29)

- **TOIN learning** — re-attached. `crush()` and `_smart_crush_content`
  call `toin.record_compression()` after a real compression (filtered on
  `strategy != "passthrough"` to ignore JSON re-canonicalization).
  The retired Python class did this inline; the bridge keeps the
  highest-traffic strategy fueling the learning loop.
- **CCR marker emission** — honored end-to-end. Both
  `ccr_config.enabled=False` and
  `ccr_config.inject_retrieval_marker=False` flip the Rust crusher's
  `enable_ccr_marker` field; the lossy row-drop path then skips both
  the marker text and the CCR store write. Scope: gates only the
  row-drop sentinel path. Stage-3c.2 opaque-string CCR substitutions
  still emit always — they have no Python equivalent.
- **Custom relevance scorer / scorer override** — fails loud.
  `relevance_config` and `scorer` constructor args remain in the
  signature for source compat, but the shim raises
  `NotImplementedError` when either is non-None. Silently dropping a
  user-supplied scorer is a silent-fallback bug we explicitly refuse
  to ship; full plumbing lands with Stage-3c.2's relevance-crate
  Python bridge.
"""

from __future__ import annotations

import bisect
import json
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..ccr.tool_injection import CCR_TOOL_NAME
from ..config import CCRConfig, TransformResult, is_tool_excluded, unwrap_tool_call_name
from ..log_safety import describe_exception, safe_id
from ..tokenizer import Tokenizer
from ..utils import compute_short_hash, create_tool_digest_marker, deep_copy_messages
from .base import Transform
from .content_detector import normalize_concatenated_json

logger = logging.getLogger(__name__)


# Lossless-compaction renderers known to the Rust core — mirrors
# `CompactionStage::SUPPORTED_FORMAT_NAMES` in
# `crates/headroom-core/.../compaction/mod.rs`.
_SUPPORTED_COMPACTION_FORMATS = ("csv-schema", "json", "markdown-kv")


# ─── CCR sentinel ─────────────────────────────────────────────────────────
#
# When SmartCrusher's lossy path drops rows, it appends a sentinel object
# `{"_ccr_dropped": "<<ccr:HASH N_rows_offloaded>>"}` to the kept-items
# array. The LLM sees this in the prompt and can ask for the original via
# the CCR retrieval tool. Downstream consumers that iterate the array
# expecting a uniform schema (e.g. `for e in entries: e["level"]`) need
# to skip the sentinel — that's what `strip_ccr_sentinels` is for.

CCR_SENTINEL_KEY = "_ccr_dropped"


# Prefix/infix identifying the scalar-array drop sentinel emitted by the
# Rust crusher when string/number/mixed array items are dropped with
# `enable_ccr_marker` on (headroomlabs-ai/headroom#3650). Unlike the
# dict sentinel object above, this one is a plain string so string
# arrays keep a uniform element type.
SCALAR_SENTINEL_PREFIX = "… "
SCALAR_SENTINEL_INFIX = " more items "


# The exact marker text Rust writes (`crusher.rs`): a dict array's drop sentinel
# carries `<<ccr:HASH N_rows_offloaded>>`, a scalar array's `… N more items
# <<ccr:HASH N_items_offloaded>>`. HASH is lowercase hex.
_ROWS_DROP_MARKER = re.compile(r"<<ccr:[0-9a-f]+ \d+_rows_offloaded>>")
_ITEMS_DROP_MARKER = re.compile(r"… \d+ more items <<ccr:[0-9a-f]+ \d+_items_offloaded>>")


def _is_rust_drop_sentinel(item: Any) -> bool:
    """True only for the exact entry Rust appends when it drops rows.

    Stricter than `is_ccr_sentinel` (a consumer-side filter that accepts any
    dict with the key): a row of the caller's own data may carry a
    ``_ccr_dropped`` field, and only the one-key dict with Rust's marker
    text, or the scalar marker string, is metadata.
    """
    if isinstance(item, dict):
        marker = item.get(CCR_SENTINEL_KEY)
        return (
            item.keys() == {CCR_SENTINEL_KEY}
            and isinstance(marker, str)
            and _ROWS_DROP_MARKER.fullmatch(marker) is not None
        )
    return isinstance(item, str) and _ITEMS_DROP_MARKER.fullmatch(item) is not None


def _is_rust_constants_sentinel(item: Any) -> bool:
    """True only for the exact leading entry Rust writes when it factors out
    constants: a dict whose one key is ``_constant_fields`` holding a
    non-empty dict. A caller's row with other keys is payload."""
    return (
        isinstance(item, dict)
        and item.keys() == {"_constant_fields"}
        and isinstance(item["_constant_fields"], dict)
        and bool(item["_constant_fields"])
    )


def is_ccr_sentinel(item: Any) -> bool:
    """True if `item` is a CCR-dropped sentinel.

    Covers both sentinel shapes: the dict object (``{"_ccr_dropped": ...}``)
    emitted for dict arrays, and the plain-string sentinel
    (``"… N more items <<ccr:HASH N_items_offloaded>>"``) appended to
    string/number/mixed arrays when items are dropped
    (headroomlabs-ai/headroom#3650).
    """
    if isinstance(item, dict):
        return CCR_SENTINEL_KEY in item
    return (
        isinstance(item, str)
        and item.startswith(SCALAR_SENTINEL_PREFIX)
        and SCALAR_SENTINEL_INFIX in item
        and "<<ccr:" in item
    )


def strip_ccr_sentinels(items: Any) -> Any:
    """Return `items` with any CCR-dropped sentinel objects filtered out.

    Pass this through any iteration over a compressed array's contents
    when your code expects a uniform-schema list of records. The dict
    sentinel carries a `<<ccr:HASH ...>>` marker for the LLM and shouldn't
    be confused for a record — it has only the `_ccr_dropped` key. The
    string sentinel (scalar arrays) likewise marks dropped items without
    pretending to be data.

    Non-list inputs pass through unchanged so callers can wrap whatever
    `json.loads` returned without first checking the shape.
    """
    if not isinstance(items, list):
        return items
    return [x for x in items if not is_ccr_sentinel(x)]


# ─── Tool-name attribution ────────────────────────────────────────────────


def _build_tool_name_index(messages: list[dict[str, Any]]) -> dict[str, str]:
    """Map tool_call_id/tool_use_id → effective tool name in both wire formats.

    Skips entries where id or name is missing; those calls still crush, but
    won't contribute a tool-name to the ``smart_crush`` tag.
    """
    index: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            tc_id = tc.get("id")
            function = tc.get("function") or {}
            name = function.get("name")
            if tc_id and isinstance(name, str) and name:
                index[tc_id] = unwrap_tool_call_name(name, function.get("arguments"))
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                bid = block.get("id")
                name = block.get("name")
                if bid and isinstance(name, str) and name:
                    index[bid] = unwrap_tool_call_name(name, block.get("input"))
    return index


def _format_smart_crush_transform(count: int, tool_names: list[str]) -> str:
    """Format ``smart_crush:<count>[:<name1,name2,...>]``.

    Names are included when known so consumers can show what was crushed. Empty
    names fall back to the count-only form for backwards compatibility.
    """
    if tool_names:
        return f"smart_crush:{count}:{','.join(tool_names)}"
    return f"smart_crush:{count}"


# ─── Public dataclasses ───────────────────────────────────────────────────


@dataclass
class CrushResult:
    """Result from `SmartCrusher.crush()`.

    Used by `ContentRouter` when routing JSON arrays to `SmartCrusher`.
    """

    compressed: str
    original: str
    was_modified: bool
    strategy: str = "passthrough"


@dataclass
class SmartCrusherConfig:
    """Configuration for SmartCrusher.

    SCHEMA-PRESERVING: output contains only items from the original
    array. No wrappers, no generated text, no metadata keys.

    Field names + defaults match the Rust `SmartCrusherConfig` byte-for-
    byte; the shim copies these straight into the PyO3 constructor.
    """

    enabled: bool = True
    min_items_to_analyze: int = 5
    min_tokens_to_crush: int = 200
    variance_threshold: float = 2.0
    uniqueness_threshold: float = 0.1
    similarity_threshold: float = 0.8
    max_items_after_crush: int = 15
    preserve_change_points: bool = True
    factor_out_constants: bool = False
    include_summaries: bool = False
    use_feedback_hints: bool = True
    toin_confidence_threshold: float = 0.5
    dedup_identical_items: bool = True
    first_fraction: float = 0.3
    last_fraction: float = 0.15
    # Minimum byte-savings ratio for the lossless Table/CSV compaction
    # path to win over the lossy path (0.15, matching the Rust default —
    # the two must stay in lockstep, see config.rs). Lossless output
    # needs no CCR retrieval round-trip when the model wants more rows,
    # so it gets a lower bar than the lossy path. Mainly raised in tests
    # and KV experiments — KV repeats field names per row, so it clears
    # the gate less often than CSV.
    lossless_min_savings_ratio: float = 0.15
    # Strict lossless mode. When True, lossless tabular compaction still
    # applies, but any path that would otherwise emit a CCR marker — the
    # lossy row-drop sentinel AND opaque-blob offload — leaves the content
    # uncompacted instead. The output is always marker-free and fully
    # byte-recoverable: rows are never dropped and opaque cells render
    # inline. Default False (markers allowed). Mirrors the Rust default.
    lossless_only: bool = False

    # Compaction heuristics (mirror Rust CompactConfig; see
    # crates/headroom-core/src/transforms/smart_crusher/compaction/compactor.rs).
    # A field is "core" if present in at least this fraction of rows.
    compaction_core_field_fraction: float = 0.8
    # Below this fraction of core keys, treat the array as heterogeneous
    # and look for a discriminator to bucket by.
    compaction_heterogeneous_core_ratio: float = 0.6
    # Cap on inner-key count for nested-uniform flattening.
    compaction_max_flatten_inner_keys: int = 6
    # Bucket-count bounds for discriminator usefulness.
    compaction_min_buckets: int = 2
    compaction_max_buckets: int = 8

    # ─── Audit-safe mode (#1705) ───────────────────────────────────────
    # Opt-in. `crush_array_json`'s row selection (Rust-side statistical
    # sampling) has no concept of "this row must not disappear from the
    # prompt" — a rare compliance/audit-trail row can be sampled out or
    # replaced by a `<<ccr:...>>` retrieval marker like any other row.
    # When `audit_safe=True` and `protected_patterns` is non-empty,
    # `crush_array_json` scans rows for pattern matches before
    # compression, then guarantees matched rows survive in the
    # compressed output verbatim — not dropped, not marker-only. This
    # field never reaches the Rust config (`_rust_cfg_kwargs` excludes
    # it); it's pure Python post-processing around the Rust call.
    audit_safe: bool = False
    # Strings or regexes. A row is "protected" if any pattern matches
    # its canonical JSON text (`json.dumps(row, sort_keys=True)`).
    protected_patterns: list[str] | None = None
    # If protected rows still can't be fully preserved after the
    # splice-back pass (defensive — should only trip on internal
    # bugs), fail closed by returning the original, uncompressed array
    # instead of a result with fewer protected-row matches than the
    # input had. When False, ship the best-effort result with a
    # logged warning instead of refusing to compress.
    fail_closed_on_protected_loss: bool = True


# ─── Rust-backed SmartCrusher ─────────────────────────────────────────────


class SmartCrusher(Transform):
    """Rust-backed `SmartCrusher` (via PyO3 / `headroom._core`).

    Same `__init__` and method shapes as the retired Python class —
    drop-in replacement. The `crush()` and `_smart_crush_content()`
    methods delegate every byte to Rust; `apply()` keeps the
    Transform-protocol orchestration in Python (message walking,
    digest-marker insertion, token counting) since that's mostly glue
    around the per-message compression call.
    """

    name = "smart_crusher"

    def __init__(
        self,
        config: SmartCrusherConfig | None = None,
        relevance_config: Any = None,
        scorer: Any = None,
        ccr_config: CCRConfig | None = None,
        with_compaction: bool = True,
        observer: Any = None,
        compaction_format: str | None = None,
        lossless_only: bool | None = None,
    ):
        # Hard import — no Python fallback. If the wheel is missing the
        # caller must build it (scripts/build_rust_extension.sh) or
        # install a prebuilt one. Failing loudly is better than silent
        # degradation; see feedback memory `feedback_no_silent_fallbacks.md`.
        from headroom._core import (
            SmartCrusher as _RustSmartCrusher,
        )
        from headroom._core import (
            SmartCrusherConfig as _RustSmartCrusherConfig,
        )

        cfg = config or SmartCrusherConfig()
        self.config = cfg
        self._with_compaction = with_compaction

        # Audit-safe mode (#1705). getattr fallbacks: callers may pass
        # the SDK-side `headroom.config.SmartCrusherConfig`, which
        # doesn't carry these fields — defaults to disabled, the safe
        # choice (no behavior change for callers who don't opt in).
        self._audit_safe = bool(getattr(cfg, "audit_safe", False))
        self._fail_closed_on_protected_loss = bool(
            getattr(cfg, "fail_closed_on_protected_loss", True)
        )
        self._protected_patterns = self._compile_protected_patterns(
            getattr(cfg, "protected_patterns", None)
        )
        # Strict lossless mode. An explicit `lossless_only=` kwarg wins
        # over the config field, so callers can flip it without rebuilding
        # a whole config. `crush(..., lossless_only=...)` overrides again
        # per call. getattr fallback: callers may pass the SDK-side
        # `headroom.config.SmartCrusherConfig`, which also carries it.
        self._lossless_only = (
            bool(getattr(cfg, "lossless_only", False))
            if lossless_only is None
            else bool(lossless_only)
        )
        # `observer`: see `headroom.transforms.observability`. The
        # legacy proxy pipeline uses SmartCrusher.apply() directly
        # (no ContentRouter); without an observer here, those
        # compressions would be invisible to per-strategy metrics —
        # exactly the silent-regression class we're guarding against.
        self._observer = observer

        # CCR config is preserved on `self` for callers that read it
        # back (`headroom.proxy.server` does). Both `enabled=False` and
        # `inject_retrieval_marker=False` collapse to the Rust crusher's
        # `enable_ccr_marker=False` gate — when either is off, the
        # lossy row-drop path skips marker emission AND the CCR store
        # write (no point storing a payload nothing in the prompt can
        # reference; storing it under `enabled=False` would also be a
        # surprise side effect the user explicitly disabled).
        #
        # Default falls through to `CCRConfig()` so direct callers
        # (the proxy and tests that don't pass an explicit config) get
        # the documented dataclass defaults (`enabled=True,
        # inject_retrieval_marker=True`). The previous override here
        # set `inject_retrieval_marker=False` as a no-op-intent hack
        # back when the Rust port silently ignored the flag; now that
        # the flag is honored, that override would actively suppress
        # markers + store writes for every caller.
        #
        # Scope: gates ONLY the row-drop sentinel path. Stage-3c.2
        # opaque-string CCR substitutions still emit always — they have
        # no Python equivalent and no production caller has asked for
        # them to be suppressed.
        if ccr_config is None:
            self._ccr_config = CCRConfig()
        else:
            self._ccr_config = ccr_config

        # `relevance_config` and `scorer` remain in the signature for
        # source compatibility, but the Rust port doesn't support
        # overrides yet (it always uses `HybridScorer` from the
        # relevance crate; the Python-bridged constructor surface
        # arrives in Stage 3c.2). Silently dropping a user-supplied
        # scorer would be a textbook silent fallback — if a caller
        # depends on a custom scoring function and we ignore it, the
        # compression they get back is wrong in a way they cannot see.
        # Fail loud instead. See `feedback_no_silent_fallbacks.md`.
        if relevance_config is not None or scorer is not None:
            raise NotImplementedError(
                "SmartCrusher: custom `relevance_config` / `scorer` "
                "overrides are not yet supported by the Rust-backed "
                "implementation. Pass `None` to use the default "
                "HybridScorer. Tracked in RUST_DEV.md; full support "
                "lands with Stage 3c.2's relevance-crate Python bridge."
            )

        # Lazy TOIN handle. Loaded on first compression that has items
        # to learn from. Skipping import at __init__ keeps cold-start
        # fast for environments where telemetry is disabled.
        self._toin: Any = None
        self._toin_load_failed = False

        # F2.2: per-request CompressionPolicy, set from
        # ``kwargs["compression_policy"]`` at the start of ``apply()``
        # and read by ``_record_to_toin`` to gate TOIN writes when
        # ``policy.toin_read_only`` is true (Subscription mode).
        # Defaults to ``None`` so the direct ``crush()`` / ``crush_array_json()``
        # / ``compact_document_json()`` entry points (which don't go
        # through ``apply()``) keep their pre-F2.2 behaviour: TOIN
        # writes are not gated. Same pattern as the existing
        # ``_runtime_target_ratio`` / ``_runtime_kompress_model``
        # fields in ContentRouter.
        self._runtime_compression_policy: Any = None

        # Build the Rust crusher with every field from the Python
        # config, plus the relevance_threshold default (0.3) — the
        # Python dataclass doesn't carry that field; it lives on
        # `RelevanceScorerConfig` instead. Kept as a kwargs dict so the
        # per-call `crush(..., lossless_only=...)` override can rebuild an
        # alternate crusher with just that one field flipped.
        self._RustSmartCrusher = _RustSmartCrusher
        self._RustSmartCrusherConfig = _RustSmartCrusherConfig
        self._rust_cfg_kwargs = {
            "enabled": cfg.enabled,
            "min_items_to_analyze": cfg.min_items_to_analyze,
            "min_tokens_to_crush": cfg.min_tokens_to_crush,
            "variance_threshold": cfg.variance_threshold,
            "uniqueness_threshold": cfg.uniqueness_threshold,
            "similarity_threshold": cfg.similarity_threshold,
            "max_items_after_crush": cfg.max_items_after_crush,
            "preserve_change_points": cfg.preserve_change_points,
            "factor_out_constants": cfg.factor_out_constants,
            "include_summaries": cfg.include_summaries,
            "use_feedback_hints": cfg.use_feedback_hints,
            "toin_confidence_threshold": cfg.toin_confidence_threshold,
            "dedup_identical_items": cfg.dedup_identical_items,
            "first_fraction": cfg.first_fraction,
            "last_fraction": cfg.last_fraction,
            "relevance_threshold": 0.3,
            "enable_ccr_marker": (
                self._ccr_config.enabled and self._ccr_config.inject_retrieval_marker
            ),
            "lossless_only": self._lossless_only,
            # getattr fallbacks: callers may pass the structurally-similar
            # `headroom.config.SmartCrusherConfig` (MCP server, SDK) or a
            # pre-existing config object that predates these fields.
            "lossless_min_savings_ratio": getattr(cfg, "lossless_min_savings_ratio", 0.15),
            "compaction_core_field_fraction": getattr(cfg, "compaction_core_field_fraction", 0.8),
            "compaction_heterogeneous_core_ratio": getattr(
                cfg, "compaction_heterogeneous_core_ratio", 0.6
            ),
            "compaction_max_flatten_inner_keys": getattr(
                cfg, "compaction_max_flatten_inner_keys", 6
            ),
            "compaction_min_buckets": getattr(cfg, "compaction_min_buckets", 2),
            "compaction_max_buckets": getattr(cfg, "compaction_max_buckets", 8),
        }
        # Default: lossless-first compaction (PR4). Lossless wins for
        # cleanly tabular input where it saves ≥ 30% bytes; otherwise
        # falls through to the lossy path with CCR-Dropped retrieval
        # markers. Pass `with_compaction=False` to opt into the
        # pre-PR4 lossy-only path (used by retention-property tests
        # that depend on row-level item preservation).
        #
        # `compaction_format` picks the lossless renderer:
        # "csv-schema" (default), "json", or "markdown-kv" (opt-in
        # trade of tokens for model read accuracy). Falls back to the
        # HEADROOM_COMPACTION_FORMAT env var when the kwarg is None.
        # Ignored when with_compaction=False.
        resolved_format = compaction_format or os.environ.get(
            "HEADROOM_COMPACTION_FORMAT", "csv-schema"
        )
        # Validate even when with_compaction=False: an explicit bogus
        # format (kwarg or env var) is a misconfiguration that should be
        # visible, not silently accepted because the knob happens to be
        # ignored on this path.
        if resolved_format not in _SUPPORTED_COMPACTION_FORMATS:
            raise ValueError(
                f"unknown compaction format {resolved_format!r}; "
                f"expected one of: {', '.join(_SUPPORTED_COMPACTION_FORMATS)}"
            )
        self._compaction_format = resolved_format if with_compaction else None
        self._resolved_compaction_format = resolved_format
        # Cache of Rust crushers keyed by lossless_only, so a per-call
        # override builds the alternate at most once.
        self._rust_by_lossless_only: dict[bool, Any] = {}
        self._rust_override: Any = None
        self._build_rust(self._lossless_only)

    def _build_rust(self, lossless_only: bool) -> Any:
        """Build (and cache) the Rust crusher for a `lossless_only` value."""
        from ..ccr import context_mode

        # The Rust crusher keeps each original it cut: in context mode it must
        # die with the request.
        state = context_mode.current()
        if state:
            cache = state.crushers.setdefault(self, {})
        else:
            cache = {} if context_mode.context_mode() else self._rust_by_lossless_only
        cached = cache.get(lossless_only)
        if cached is not None:
            return cached
        kwargs = dict(self._rust_cfg_kwargs)
        kwargs["lossless_only"] = lossless_only
        rust_cfg = self._RustSmartCrusherConfig(**kwargs)
        if not self._with_compaction:
            rust = self._RustSmartCrusher.without_compaction(rust_cfg)
        elif self._resolved_compaction_format == "csv-schema":
            # Keep the `new()` constructor for the default path so its
            # byte-parity coverage stays on the exact production codepath.
            rust = self._RustSmartCrusher(rust_cfg)
        else:
            rust = self._RustSmartCrusher.with_compaction_format(
                rust_cfg, self._resolved_compaction_format
            )
        cache[lossless_only] = rust
        return rust

    @property
    def _rust(self) -> Any:
        if self._rust_override is not None:
            return self._rust_override
        return self._build_rust(self._lossless_only)

    @_rust.setter
    def _rust(self, crusher: Any) -> None:
        self._rust_override = crusher

    @_rust.deleter
    def _rust(self) -> None:
        self._rust_override = None

    def crush(
        self,
        content: str,
        query: str = "",
        bias: float = 1.0,
        lossless_only: bool | None = None,
        record_toin: bool = True,
    ) -> CrushResult:
        """Crush a single JSON content string.

        Mirrors the retired Python method. Returns a `CrushResult`
        dataclass so call sites that destructure with `asdict()` keep
        working.

        `lossless_only` overrides the configured strict-lossless mode for
        this call only. When `True`, the output is guaranteed marker-free
        and byte-recoverable: lossless tabular compaction still applies,
        but any path that would need a CCR marker (row-drop or
        opaque-blob offload) leaves the content uncompacted instead.
        `None` (default) uses the instance's configured value.

        `record_toin=False` skips the TOIN write for this call only. The
        ContentRouter passes it when the request's ``CompressionPolicy``
        has ``toin_read_only=True`` (Subscription, F2.2): the crusher is
        shared across concurrent requests, so the gate has to travel with
        the call rather than through ``_runtime_compression_policy``.
        """
        # Web search tools often return space-separated JSON objects
        # (``{...} {...} {...}``) rather than a real array. The Rust crusher
        # only compresses JSON arrays, so normalize that shape first —
        # otherwise it passes through at 0% compression (#1741).
        given = content
        normalized = normalize_concatenated_json(content)
        if normalized is not None:
            content = normalized
        rust = (
            self._rust
            if lossless_only is None or bool(lossless_only) == self._lossless_only
            else self._build_rust(bool(lossless_only))
        )
        try:
            protected = self._scan_protected_rows(content)
        except RecursionError:
            # Too deeply nested to scan for protected rows: compressing it
            # would drop the audit-safe guarantee, so keep the input.
            return CrushResult(compressed=given, original=given, was_modified=False)
        r = rust.crush(content, query, bias)
        compressed, was_modified, strategy = r.compressed, r.was_modified, r.strategy
        if protected:
            # ContentRouter reaches the crusher only through crush(), so
            # audit_safe (#1705) has to hold here as well as in
            # `_smart_crush_content()`.
            compressed, was_modified, strategy = self._apply_audit_safe_protection_to_content(
                protected, content, compressed, was_modified, strategy
            )
        # Bridge any CCR markers emitted by the Rust crusher into the
        # Python compression_store so /v1/retrieve resolves them; a marker
        # the store did not take points nowhere, so keep the input instead.
        # See `_mirror_ccr_to_python_store` for full rationale.
        if not self._mirror_ccr_to_python_store(
            rendered=compressed,
            strategy=strategy,
            query_context=query,
            tool_name=None,
            rust=rust,
        ):
            return CrushResult(compressed=given, original=given, was_modified=False)
        # Re-attach the TOIN learning loop. The retired Python class
        # recorded compressions into TOIN inline; the Rust port doesn't
        # know about TOIN, and `ContentRouter._record_to_toin` skips
        # SmartCrusher on the assumption SmartCrusher records its own.
        # Bridging the gap here keeps JSON-array compressions fueling
        # the learning system.
        #
        # Record actual transformations with a non-passthrough strategy.
        # Rust preserves original bytes when the parsed value is unchanged,
        # including no-op decisions that retain diagnostic strategy info.
        if record_toin and was_modified and strategy != "passthrough":
            self._record_to_toin(
                original=content,
                compressed=compressed,
                strategy=strategy,
                query_context=query,
                tool_name=None,
            )
        return CrushResult(
            compressed=compressed,
            original=r.original,
            was_modified=was_modified,
            strategy=strategy,
        )

    # ─── Audit-safe protection (#1705) ─────────────────────────────────
    #
    # `crush_array_json`'s Rust-side row selection is purely statistical
    # (variance, anomaly, position) — it has no notion of "this row is
    # legally/compliance-significant and must stay visible in the
    # prompt." Audit-safe mode bolts that on in Python: scan for
    # pattern matches before compression, then guarantee matched rows
    # survive the compressed output (never dropped, never marker-only).

    @staticmethod
    def _compile_protected_patterns(patterns: list[str] | None) -> list[re.Pattern[str]]:
        """Compile `protected_patterns` once at construction time.

        A pattern that fails to compile is a caller bug, not something
        to swallow — silently treating an invalid regex as "no rows
        protected" would defeat the entire point of audit-safe mode
        (rows the caller believes are protected wouldn't be).
        """
        if not patterns:
            return []
        compiled = []
        for p in patterns:
            try:
                compiled.append(re.compile(p))
            except re.error as e:
                raise ValueError(
                    f"SmartCrusher: invalid protected_patterns regex {p!r}: {e}"
                ) from e
        return compiled

    @staticmethod
    def _canon(item: Any) -> str:
        """Canonical JSON text for a row.

        Used both for protected-pattern matching and for identity
        comparison across the crush boundary — kept rows are
        re-serialized by Rust, so rows are matched by content, not by
        Python object identity. ``ensure_ascii=False`` so a pattern such
        as ``Kraków`` sees the characters, not ``\\u00f3`` escapes.
        """
        return json.dumps(item, sort_keys=True, default=str, ensure_ascii=False)

    def _row_matches_protected(self, item: Any) -> bool:
        text = self._canon(item)
        return any(p.search(text) for p in self._protected_patterns)

    def _scan_protected_rows(self, items_json_or_content: str) -> list[Any]:
        """Rows matching any `protected_patterns` entry, or `[]` when
        audit-safe mode is off, no patterns are configured, or the
        input doesn't parse as a JSON array (nothing row-shaped to
        protect — e.g. raw CSV/log text, out of scope for this mode)."""
        if not (self._audit_safe and self._protected_patterns):
            return []
        try:
            parsed = json.loads(items_json_or_content)
        except (json.JSONDecodeError, ValueError):
            return []
        if not isinstance(parsed, list):
            return []
        return [item for item in parsed if self._row_matches_protected(item)]

    def _splice_missing_protected(
        self, protected: list[Any], kept: list[Any]
    ) -> tuple[list[Any], int]:
        """Append any `protected` row missing from `kept` (identity by
        canonical JSON, multiplicity-aware via `Counter` so duplicate
        protected rows are each accounted for individually).

        Returns `(kept_with_splice, lost_count)`. `lost_count` is
        almost always 0 after splicing — it stays non-zero only when
        something structural prevents the appended row from being
        recognized as a survivor (defensive; see call sites).
        """
        available = Counter(self._canon(item) for item in kept)
        missing = []
        for item in protected:
            key = self._canon(item)
            if available[key] > 0:
                available[key] -= 1
            else:
                missing.append(item)

        if missing:
            kept = kept + missing

        surviving = Counter(self._canon(item) for item in kept)
        needed = Counter(self._canon(item) for item in protected)
        lost = sum(max(0, count - surviving[key]) for key, count in needed.items())
        return kept, lost

    @staticmethod
    def _source_rows(text: str) -> list[Any] | None:
        """The rows of a JSON array string, or `None` when it is not one."""
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return None
        return parsed if isinstance(parsed, list) else None

    @staticmethod
    def _is_positional_rewrite(kept: Any, source: Any) -> bool:
        """Whether `kept` can be Rust's in-place rewrite of the `source` entry.

        This is everything the recursive path can do to one array slot:
        leave it alone, rewrite an object's values (keys are never dropped),
        rewrite a nested array (rows dropped, or compacted into a string) or
        a string (stringified JSON re-rendered, or an opaque blob replaced by
        a marker). Scalars are never touched. Rust's scalar drop sentinel is
        its own appended entry, never one slot's rewrite (unless it is the
        source entry itself).
        """
        if SmartCrusher._canon(kept) == SmartCrusher._canon(source):
            return True
        if isinstance(kept, str) and _ITEMS_DROP_MARKER.fullmatch(kept):
            return False
        if isinstance(source, dict):
            return isinstance(kept, dict) and kept.keys() == source.keys()
        if isinstance(source, list):
            return isinstance(kept, (list, str))
        return isinstance(source, str) and isinstance(kept, str)

    @staticmethod
    def _constants_fit(constants: dict[str, Any], source: list[Any]) -> bool:
        """Whether `constants` could have been factored out of `source`, by
        Rust's own rule (`analyzer.rs`): every object row holds one string form
        of the field (a missing key and null both read ``None``), and the
        constant is the first non-null value. A row with a different value of
        the same form (null next to ``"None"``) is simply left unstripped."""
        rows = [row for row in source if isinstance(row, dict)]

        def form(v: Any) -> str:
            if isinstance(v, str):
                return v
            if v is None or isinstance(v, bool):
                return str(v)
            # shortcut: a float in exponent form may spell differently than
            # serde does; only matters for such a float used as a constant
            return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

        for k, v in constants.items():
            first = next((row[k] for row in rows if row.get(k) is not None), None)
            if first is None or SmartCrusher._canon(first) != SmartCrusher._canon(v):
                return False
            if {form(row.get(k)) for row in rows} != {form(v)}:
                return False
        return True

    def _restore_protected_in_source_order(
        self, source: list[Any], kept: list[Any]
    ) -> list[Any] | None:
        """`kept` with every protected `source` row present verbatim, once,
        at its source position; `None` when positions cannot be established.

        Rust emits exactly two shapes, told apart by its own metadata entries
        and never by what a row looks like:

        * Positional: no metadata entry and one entry per source row. Slot
          ``i`` is Rust's rewrite of source row ``i`` (see
          `_is_positional_rewrite`), so a protected row is swapped back in
          its slot, whatever Rust did to its neighbours.
        * Row-drop: a subsequence of the source rows, behind a leading
          `_constant_fields` entry when constants were factored out and
          before a trailing drop sentinel (or alone, with markers off). A
          dropped protected row goes back between its retained neighbours.

        An edge entry is metadata only when it is exactly what Rust writes
        (`_is_rust_constants_sentinel`, `_is_rust_drop_sentinel`; a leading
        one also needs three or more entries, since Rust factors constants
        only out of two or more kept rows, and only constants its analyzer
        would pick, `_constants_fit`) and does not equal the source row at that
        edge. A row that merely carries such a key is payload. When
        an edge entry could be either, both readings are tried: they must
        place the rows identically, else `None`. `None` is also the answer
        for reordered rows, an entry no rewrite can produce, and a
        subsequence that can be laid over the source in two ways that place a
        protected row differently. The caller keeps the input, so a protected
        row is never moved, duplicated or lost.
        """
        wanted = {i for i, row in enumerate(source) if self._row_matches_protected(row)}
        if not wanted:
            return kept
        canon_source = [self._canon(row) for row in source]

        lead_reads: list[Any] = [None]
        if (
            len(kept) >= 3
            and _is_rust_constants_sentinel(kept[0])
            and self._canon(kept[0]) != canon_source[0]
            and self._constants_fit(kept[0]["_constant_fields"], source)
        ):
            lead_reads.append(kept[0])
        tail_reads: list[Any] = [None]
        if kept and _is_rust_drop_sentinel(kept[-1]) and self._canon(kept[-1]) != canon_source[-1]:
            tail_reads.append(kept[-1])

        placements = []
        for lead in lead_reads:
            for tail in tail_reads:
                body = kept[(lead is not None) : len(kept) - (tail is not None)]
                placed = self._place_protected(source, canon_source, wanted, body, lead, tail)
                if placed is not None:
                    placements.append(placed)
        if not placements:
            return None
        shape = [self._canon(r) for r in placements[0]]
        if any([self._canon(r) for r in other] != shape for other in placements[1:]):
            return None
        return placements[0]

    def _place_protected(
        self,
        source: list[Any],
        canon_source: list[str],
        wanted: set[int],
        body: list[Any],
        lead: Any,
        tail: Any,
    ) -> list[Any] | None:
        """One reading of `_restore_protected_in_source_order`: `body` is the
        kept rows between `lead` and `tail` (either may be `None`)."""
        if lead is None and tail is None and len(body) == len(source):
            if not all(
                self._is_positional_rewrite(k, s) for k, s in zip(body, source, strict=True)
            ):
                return None
            return [source[i] if i in wanted else k for i, k in enumerate(body)]

        if len(body) > len(source):
            return None
        match_source = canon_source
        if lead is not None:
            # Factored rows lost the constant keys; strip the source the same way.
            constants = {k: self._canon(v) for k, v in lead["_constant_fields"].items()}
            match_source = [
                self._canon(
                    {k: v for k, v in row.items() if constants.get(k) != self._canon(v)}
                    if isinstance(row, dict)
                    else row
                )
                for row in source
            ]
        canon_body = [self._canon(row) for row in body]
        at: dict[str, list[int]] = {}
        for i, c in enumerate(match_source):
            at.setdefault(c, []).append(i)

        def lay(backward: bool) -> list[Any] | None:
            """Lay the retained rows over the source, earliest or latest match first."""
            slots: list[int] = []
            bound = len(source) if backward else -1
            for c in reversed(canon_body) if backward else canon_body:
                hits = at.get(c, [])
                j = (
                    bisect.bisect_left(hits, bound) - 1
                    if backward
                    else bisect.bisect_right(hits, bound)
                )
                if not 0 <= j < len(hits):
                    return None
                bound = hits[j]
                slots.append(bound)
            slots.sort()
            placed = dict(zip(slots, body, strict=True))
            placed.update({i: source[i] for i in wanted})
            rows = [placed[i] for i in sorted(placed)]
            return [
                *([lead] if lead is not None else []),
                *rows,
                *([tail] if tail is not None else []),
            ]

        first, last = lay(False), lay(True)
        if first is None or last is None:
            return None
        if [self._canon(r) for r in first] != [self._canon(r) for r in last]:
            return None
        return first

    @staticmethod
    def _restores_every_source_row(source: list[Any], restored: list[Any]) -> bool:
        """Whether `restored`, less Rust's edge metadata, is the source rows in order.

        Then every row Rust dropped or rewrote is back verbatim and the only
        thing left of the compression is generated metadata (a drop marker, a
        constants lead) that points at rows still present inline. The caller
        returns the input unchanged instead of a larger, marker-bearing copy.
        """
        want = [SmartCrusher._canon(row) for row in source]
        for lead in (0, 1):
            for tail in (0, 1):
                body = restored[lead : len(restored) - tail]
                if len(body) == len(want) and [SmartCrusher._canon(r) for r in body] == want:
                    return True
        return False

    @staticmethod
    def _log_positions_unknown(source_rows: int, kept_rows: int) -> None:
        """Debug line for the fail-closed fork: counts only, never row text."""
        logger.debug(
            "SmartCrusher audit_safe: could not place %d kept row(s) against %d source row(s); "
            "keeping the input uncompressed.",
            kept_rows,
            source_rows,
        )

    def _apply_audit_safe_protection(
        self,
        protected: list[Any],
        original_items_json: str,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        """Guarantee every row in `protected` survives in `result["items"]`.

        Two phases:
        1. Splice — any protected row missing from the compressed
           output (statistically sampled out, or moved behind an
           opaque `<<ccr:...>>` retrieval marker) is appended back
           into `items` verbatim.
        2. Verify — re-count protected-row survivors after splicing.
           If the count is still short (defensive: should only trip
           on an internal bug, e.g. the lossless table path rendering
           rows into a non-addressable CSV blob), fail closed by
           returning the original uncompressed array, or ship the
           spliced result with a logged warning, per
           `fail_closed_on_protected_loss`.
        """
        kept_json = result.get("items")
        try:
            kept = json.loads(kept_json) if isinstance(kept_json, str) else list(kept_json or [])
        except (json.JSONDecodeError, ValueError):
            kept = []

        before = kept
        source = self._source_rows(original_items_json)
        if source is not None:
            restored = self._restore_protected_in_source_order(source, kept)
            if restored is None:
                self._log_positions_unknown(len(source), len(kept))
                return {
                    "items": original_items_json,
                    "ccr_hash": None,
                    "dropped_summary": "",
                    "strategy_info": "audit_safe:fail_closed",
                    "compacted": None,
                    "compaction_kind": None,
                }
            if not result.get("compacted") and self._restores_every_source_row(source, restored):
                # Nothing is left offloaded: the input is the whole answer. A lossless
                # result keeps every row in `items` and its table in `compacted`, so
                # matching rows alone does not mean nothing was compressed.
                return {
                    "items": original_items_json,
                    "ccr_hash": None,
                    "dropped_summary": "",
                    "strategy_info": "passthrough",
                    "compacted": None,
                    "compaction_kind": None,
                }
            kept = restored
        kept, lost = self._splice_missing_protected(protected, kept)
        if kept != before:
            # Only reserialize when something was actually spliced in —
            # an unmodified `kept` stays byte-identical to Rust's output.
            # ensure_ascii=False matches serde_json (which never escapes
            # non-ASCII), so a splice doesn't turn readable unicode into
            # model-visible \uXXXX soup.
            result = dict(result)
            result["items"] = json.dumps(kept, ensure_ascii=False)
        if not lost:
            return result

        msg = (
            f"SmartCrusher audit_safe: {lost} protected row(s) could not be "
            f"preserved through compression (pattern match count decreased "
            f"even after splicing back missing rows)."
        )
        if self._fail_closed_on_protected_loss:
            logger.warning("%s Failing closed: returning original uncompressed.", msg)
            return {
                "items": original_items_json,
                "ccr_hash": None,
                "dropped_summary": "",
                "strategy_info": "audit_safe:fail_closed",
                "compacted": None,
                "compaction_kind": None,
            }
        logger.warning(
            "%s fail_closed_on_protected_loss=False — shipping best-effort result.",
            msg,
        )
        return result

    def _apply_audit_safe_protection_to_content(
        self,
        protected: list[Any],
        original_content: str,
        crushed: str,
        was_modified: bool,
        info: str,
    ) -> tuple[str, bool, str]:
        """Guarantee protected rows survive `_smart_crush_content`'s
        output — the tuple-shaped API `apply()` uses for real
        tool-output compression (`crush_array_json` is the dict-shaped
        API used by direct/test callers and the CCR retrieval flow;
        `apply()` never calls it).

        `crushed` may be a JSON array string (the common shape for the
        lossy row-drop and passthrough paths) — spliced exactly like
        `crush_array_json`. Anything else (lossless CSV/table
        rendering, an opaque marker string) has no row structure left
        to splice into, so verification falls back to counting
        protected-pattern matches in the raw text before vs. after.
        """
        try:
            parsed = json.loads(crushed)
        except (json.JSONDecodeError, ValueError):
            parsed = None

        if isinstance(parsed, list):
            kept = parsed
            source = self._source_rows(original_content)
            if source is not None:
                restored = self._restore_protected_in_source_order(source, kept)
                if restored is None:
                    self._log_positions_unknown(len(source), len(kept))
                    return original_content, False, "audit_safe:fail_closed"
                if self._restores_every_source_row(source, restored):
                    # Nothing is left offloaded: the input is the whole answer.
                    return original_content, False, "passthrough"
                kept = restored
            kept, lost = self._splice_missing_protected(protected, kept)
            # Only reserialize when something was actually spliced in —
            # see the matching comment in `_apply_audit_safe_protection`.
            candidate = json.dumps(kept, ensure_ascii=False) if kept != parsed else crushed
        else:
            lost = sum(
                max(0, len(p.findall(original_content)) - len(p.findall(crushed)))
                for p in self._protected_patterns
            )
            candidate = crushed

        if not lost:
            return candidate, was_modified, info

        msg = f"SmartCrusher audit_safe: {lost} protected pattern match(es) lost in compression."
        if self._fail_closed_on_protected_loss:
            logger.warning("%s Failing closed: returning original content uncompressed.", msg)
            return original_content, False, "audit_safe:fail_closed"
        logger.warning(
            "%s fail_closed_on_protected_loss=False — shipping best-effort result.",
            msg,
        )
        return candidate, was_modified, info

    def crush_array_json(
        self,
        items_json: str,
        query: str = "",
        bias: float = 1.0,
    ) -> dict[str, Any]:
        """Crush a JSON array directly and surface the structured result.

        Returns a dict with `items` (kept rows as JSON), `ccr_hash` (12-char
        hash if rows were dropped), `dropped_summary` (the marker text),
        `strategy_info`, `compacted` (rendered bytes when lossless won),
        and `compaction_kind`.

        Used by tests and by the proxy's CCR retrieval flow when it needs
        the hash directly rather than parsing it out of a prompt marker.

        When this instance is configured with `audit_safe=True` and a
        non-empty `protected_patterns`, rows matching any pattern are
        scanned *before* compression and guaranteed to survive in the
        returned `items` — see `_apply_audit_safe_protection`.
        """
        protected = self._scan_protected_rows(items_json)

        rust = self._rust
        result: dict[str, Any] = rust.crush_array_json(items_json, query, bias)

        if protected:
            result = self._apply_audit_safe_protection(protected, items_json, result)
        # Row-drop case: Rust returns the structured `ccr_hash` and has
        # already stashed the canonical in its own store. Mirror that
        # entry into the Python compression_store keyed by the same
        # 12-char SHA-256 hash so /v1/retrieve resolves it.
        mirrored = True
        ccr_hash = result.get("ccr_hash")
        if ccr_hash:
            mirrored = self._mirror_single_hash_to_python_store(
                ccr_hash,
                strategy=str(result.get("strategy_info") or "smart_crusher_row_drop"),
                query_context=query,
                tool_name=None,
                rust=rust,
            )
        # Opaque-blob substitutions inside the kept items also produce
        # markers. Walk the rendered shape to bridge those too.
        strategy = str(result.get("strategy_info") or "smart_crusher")
        for rendered in (result.get("items"), result.get("compacted")):
            if mirrored and isinstance(rendered, str):
                mirrored = self._mirror_ccr_to_python_store(rendered, strategy, query, None, rust)
        if not mirrored:
            # A marker the store did not take points nowhere: keep the input.
            return {
                "items": items_json,
                "ccr_hash": None,
                "dropped_summary": "",
                "strategy_info": "passthrough",
                "compacted": None,
                "compaction_kind": None,
            }
        return result

    def compact_document_json(self, doc_json: str) -> str:
        """Run the document walker on ``doc_json`` and return compacted JSON.

        Lossless walker pass over objects, arrays, and strings —
        tabular sub-arrays become CSV+schema strings, long opaque
        blobs become ``<<ccr:HASH,KIND,SIZE>>`` markers (originals
        stashed in this crusher's CCR store, so ``ccr_get`` resolves them).

        Use this when callers want pure document-shape compaction
        without per-array lossy crushing.
        """
        rust = self._rust
        result: str = rust.compact_document_json(doc_json)
        # Mirror any opaque-blob markers the walker emitted into the
        # Python store so /v1/retrieve resolves them.
        if not self._mirror_ccr_to_python_store(
            result, "smart_crusher_compact_document", "", None, rust
        ):
            return doc_json  # a marker the store did not take points nowhere
        return result

    def ccr_get(self, hash_key: str) -> str | None:
        """Look up an original payload by CCR hash from the Rust store.

        Returns the canonical-JSON serialization of the original
        `[item, item, ...]` array that the lossy path stashed before
        emitting `<<ccr:HASH ...>>`. Returns ``None`` if the hash is
        unknown, expired, or no store is configured.

        Used by the proxy's CCR retrieval tool to serve the dropped
        rows back to the LLM on demand.
        """
        result: str | None = self._rust.ccr_get(hash_key)
        return result

    def ccr_len(self) -> int:
        """Number of entries currently held by the Rust CCR store."""
        n: int = self._rust.ccr_len()
        return n

    def _smart_crush_content(
        self,
        content: str,
        query_context: str = "",
        tool_name: str | None = None,
        bias: float = 1.0,
    ) -> tuple[str, bool, str]:
        """Apply smart crushing; return `(crushed, was_modified, info)`.

        Mirrors the retired Python method's tuple shape. `tool_name` is
        threaded through to TOIN's per-tool learning records; if no
        tool name is available (e.g. the legacy pipeline doesn't have
        one in scope) the recording uses content-based signature only.

        This is the path `apply()` actually calls for every compressed
        tool/tool_result message — so it's also where audit-safe mode
        (`audit_safe=True` + `protected_patterns`, #1705) has to hook
        in to matter in production, not just via the `crush_array_json`
        convenience API. See `_apply_audit_safe_protection_to_content`.
        """
        protected = self._scan_protected_rows(content)
        rust = self._rust
        crushed, was_modified, info = rust.smart_crush_content(content, query_context, bias)
        if protected:
            crushed, was_modified, info = self._apply_audit_safe_protection_to_content(
                protected, content, crushed, was_modified, info
            )
        # Bridge any CCR markers (row-drop sentinels or opaque-blob
        # substitutions) emitted by the Rust crusher into the Python
        # compression_store so /v1/retrieve resolves them; a marker the
        # store did not take points nowhere, so keep the input instead.
        if not self._mirror_ccr_to_python_store(
            rendered=crushed,
            strategy=info or "smart_crusher",
            query_context=query_context,
            tool_name=tool_name,
            rust=rust,
        ):
            return content, False, "passthrough"
        # Match `crush()`: unchanged values must not train TOIN, even when
        # `info` contains a diagnostic about a skipped transformation.
        if was_modified and info != "passthrough":
            self._record_to_toin(
                original=content,
                compressed=crushed,
                strategy=info or "smart_crusher",
                query_context=query_context,
                tool_name=tool_name,
            )
        return crushed, was_modified, info

    def _record_to_toin(
        self,
        original: str,
        compressed: str,
        strategy: str,
        query_context: str,
        tool_name: str | None,
    ) -> None:
        """Record a successful compression into TOIN's learning store.

        Replaces the inline TOIN call the retired Python SmartCrusher
        had at the end of its compression path. Best-effort: TOIN
        failures are logged at debug level and never bubble — the
        compression itself has already happened and is correct.

        Token estimates use the `len(json) // 4` rule the retired
        implementation used. The router doesn't pass a tokenizer down
        this far, and re-tokenizing here would dominate the recording
        cost. Rough estimates are fine for learning aggregates.

        F2.2: when the active ``CompressionPolicy`` (set by
        ``apply()`` from ``kwargs["compression_policy"]``) has
        ``toin_read_only=True``, the write is skipped — Subscription
        users keep prompt-cache stability AND don't mutate the global
        TOIN learning pool from cache-sensitive traffic. Direct
        ``crush()`` / ``crush_array_json()`` callers don't set the
        policy, so they keep their pre-F2.2 write-enabled behaviour.
        """
        if self._toin_load_failed:
            return
        # F2.2 gate. Read the per-request policy set by ``apply()``;
        # ``None`` means we are not running under the Transform
        # protocol (direct caller via ``crush()``) and the legacy
        # write-enabled behaviour applies.
        policy = self._runtime_compression_policy
        if policy is not None and policy.toin_read_only:
            logger.debug(
                "SmartCrusher: skipping TOIN record_compression — "
                "policy.toin_read_only=True (auth_mode resolved as "
                "Subscription, F2.2 gate)"
            )
            return
        try:
            try:
                items = json.loads(original)
            except (json.JSONDecodeError, ValueError):
                # Not JSON — nothing structural for TOIN to learn from
                # at the array level. The Rust crusher only sets
                # `was_modified=True` on JSON-array inputs, so this
                # branch is rare; bail quietly.
                return
            if not isinstance(items, list):
                return

            from ..telemetry.models import ToolSignature

            signature = ToolSignature.from_items(items)
            original_tokens = max(1, len(original) // 4)
            compressed_tokens = max(1, len(compressed) // 4)

            if self._toin is None:
                from ..telemetry.toin import get_toin

                self._toin = get_toin()

            # Extract the kept-row count from the compressed payload
            # when possible. The lossy path emits a JSON array with a
            # `_ccr_dropped` sentinel suffix; the lossless path emits
            # CSV-schema or compact JSON. For the array case we get an
            # exact compressed_count; otherwise fall back to the rough
            # `original_count` (TOIN cares more about structural
            # signature than count precision).
            try:
                compressed_parsed = json.loads(compressed)
                compressed_count = (
                    len(strip_ccr_sentinels(compressed_parsed))
                    if isinstance(compressed_parsed, list)
                    else len(items)
                )
            except (json.JSONDecodeError, ValueError):
                compressed_count = len(items)

            self._toin.record_compression(
                tool_signature=signature,
                original_count=len(items),
                compressed_count=compressed_count,
                original_tokens=original_tokens,
                compressed_tokens=compressed_tokens,
                strategy=strategy,
                query_context=query_context if query_context else None,
                items=items[:5],  # Sample for field-level learning
            )
        except ImportError:
            # TOIN module not installed in this build — disable for
            # the lifetime of this crusher to avoid retry overhead.
            self._toin_load_failed = True
        except Exception as e:  # pragma: no cover - best effort
            logger.debug("SmartCrusher TOIN recording failed (non-fatal): %s", e)

    # ─── CCR Rust → Python store bridge ───────────────────────────────────
    #
    # Issue #389: SmartCrusher's row-drop and opaque-blob paths emit
    # `<<ccr:HASH ...>>` markers and stash the original payload in the
    # Rust process-local CCR store. /v1/retrieve queries the Python
    # `compression_store` via `get_compression_store()` — which is a
    # different store. Without an explicit bridge, every retrieve call
    # for a marker emitted by the Rust crusher returns 404.
    #
    # The bridge is straight Rust→Python mirror: extract every
    # `<<ccr:HASH>>` hash from the rendered output, fetch the canonical
    # bytes via `self._rust.ccr_get(hash)`, and call
    # `compression_store.store(..., explicit_hash=hash)` so the Python
    # store is keyed by the exact hash that's in the prompt marker.
    #
    # A missing compression_store import (a stripped CLI build) or a
    # marker whose hash the Rust store does not hold is not a failure. A
    # store error is: the mirror returns False and the caller keeps the
    # input uncompressed, since a marker nobody stored never resolves on
    # another replica. Store errors log at warning; nothing raises.

    def _mirror_ccr_to_python_store(
        self,
        rendered: str,
        strategy: str,
        query_context: str,
        tool_name: str | None,
        rust: Any = None,
    ) -> bool:
        """Walk `rendered` for any `<<ccr:HASH ...>>` markers and mirror
        each into the Python `compression_store`. Returns whether every
        marker's original was stored (True when there is none).

        `rendered` may be a JSON string (the standard SmartCrusher
        output format) or arbitrary text. We try the structured walk
        first; if that fails we fall back to a non-regex token scan.

        ``rust`` is the crusher that made the cut and so holds the originals.
        Outside a request, context mode builds a new one on each access.
        """
        # Cheap pre-filter — most outputs have no marker at all.
        if "<<ccr:" not in rendered:
            return True
        return self._mirror_ccr_markers_in_text(
            rendered,
            strategy=strategy,
            query_context=query_context,
            tool_name=tool_name,
            rust=rust,
        )

    def _mirror_ccr_markers_in_text(
        self,
        rendered: str,
        strategy: str,
        query_context: str,
        tool_name: str | None,
        rust: Any = None,
    ) -> bool:
        """Find every distinct `<<ccr:HASH...>>` hash in `rendered` and
        mirror Rust→Python store for each; whether all were stored.

        Tries JSON-tree walk first (structured, handles nested shapes);
        falls back to a token scan if `rendered` isn't valid JSON.
        Both paths avoid regex per
        ``feedback_no_silent_fallbacks``-adjacent rule that prefers
        structured parsing.
        """
        hashes: set[str] = set()
        try:
            parsed = json.loads(rendered)
            self._collect_ccr_hashes(parsed, hashes)
        except (json.JSONDecodeError, ValueError):
            # Output isn't valid JSON (rare — `smart_crush_content`
            # always re-serializes via `python_safe_json_dumps`). Fall
            # through to a string-token scan so we still bridge.
            self._collect_ccr_hashes_from_string(rendered, hashes)
        return all(
            self._mirror_single_hash_to_python_store(
                h,
                strategy=strategy,
                query_context=query_context,
                tool_name=tool_name,
                rust=rust,
            )
            for h in hashes
        )

    @staticmethod
    def _collect_ccr_hashes(value: Any, sink: set[str]) -> None:
        """Recursively walk a parsed-JSON value, appending every CCR
        hash found inside string leaves to `sink`. Never raises."""
        if isinstance(value, str):
            SmartCrusher._collect_ccr_hashes_from_string(value, sink)
            return
        if isinstance(value, dict):
            for v in value.values():
                SmartCrusher._collect_ccr_hashes(v, sink)
            return
        if isinstance(value, list):
            for v in value:
                SmartCrusher._collect_ccr_hashes(v, sink)
            return
        # ints/bools/None/floats — no markers possible

    @staticmethod
    def _collect_ccr_hashes_from_string(s: str, sink: set[str]) -> None:
        """Extract every `<<ccr:HASH...>>` hash from a string by
        substring scan (no regex). The marker grammar is fixed:

            <<ccr:HASH<sep>...>>

        where ``HASH`` is `[0-9a-f]+` and ``<sep>`` is one of the
        delimiters the Rust emitters use today: a single space (the
        row-drop summary, ``<<ccr:abc 100_rows_offloaded>>``) or a
        comma (the opaque-blob marker, ``<<ccr:abc,base64,4.5KB>>``).
        We accept either delimiter and tolerate `>>` as the terminator
        (the case where the marker is just `<<ccr:abc>>` with no
        suffix, used by the bare CCR helpers).
        """
        idx = 0
        prefix = "<<ccr:"
        n = len(s)
        while True:
            start = s.find(prefix, idx)
            if start == -1:
                return
            cursor = start + len(prefix)
            end = cursor
            while end < n and s[end] in "0123456789abcdefABCDEF":
                end += 1
            if end == cursor:
                # No hex chars after `<<ccr:` — not a real marker.
                idx = cursor
                continue
            hash_str = s[cursor:end].lower()
            sink.add(hash_str)
            idx = end

    def _mirror_single_hash_to_python_store(
        self,
        ccr_hash: str,
        strategy: str,
        query_context: str,
        tool_name: str | None,
        rust: Any = None,
    ) -> bool:
        """Mirror a single Rust-stored CCR entry into the Python
        compression_store, keyed by `ccr_hash`. False when the store did
        not take it; True when stored or there is nothing to mirror.
        """
        canonical = (rust or self._rust).ccr_get(ccr_hash)
        if canonical is None:
            # Rust store doesn't have it — either the marker came from
            # somewhere else (defensive: another transform's marker
            # leaked into our input), or the entry expired between
            # emission and mirror. Either way, nothing to mirror.
            logger.debug(
                "CCR mirror: hash %s not in Rust store (skipped)",
                ccr_hash,
            )
            return True
        try:
            from ..cache.compression_store import get_compression_store
        except ImportError:
            # Stripped build without the compression_store module.
            # Mirror is a no-op; Rust side still serves the data.
            logger.debug("CCR mirror: compression_store module unavailable")
            return True
        try:
            store = get_compression_store()
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("CCR mirror: cannot get compression_store (%s)", safe_id(e))
            return False
        # The TTL on the Python store defaults to 30 minutes — same as
        # the Rust store's `DEFAULT_TTL` (see crates/headroom-core/src/
        # ccr/mod.rs). No need to override.
        try:
            store.store(
                original=canonical,
                # The "compressed" payload for the row-drop case isn't
                # readily available here (the rendered output may be
                # only one of many crushed sub-arrays). Use the marker
                # itself as a placeholder — `/v1/retrieve` returns
                # `original_content` and `compressed` isn't surfaced.
                compressed=f"<<ccr:{ccr_hash}>>",
                tool_name=tool_name,
                query_context=query_context if query_context else None,
                compression_strategy=strategy,
                explicit_hash=ccr_hash,
            )
            return True
        except ValueError:
            # explicit_hash validation failed — the marker had a
            # malformed hash (shouldn't happen in practice).
            logger.warning(
                "CCR mirror: invalid hash %r from rendered marker",
                ccr_hash,
            )
            return False
        except Exception as e:
            # Store backends can echo the payload in errors, so no level logs it;
            # describe_exception keeps only types and code locations.
            logger.warning("CCR mirror: store write failed (%s) for hash %s", safe_id(e), ccr_hash)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("CCR mirror store failure detail: %s", describe_exception(e))
            return False

    def _extract_context_from_messages(self, messages: list[dict[str, Any]]) -> str:
        """Build a query string from the last 5 user messages + recent
        assistant tool-call arguments. Used by `apply()` to derive the
        relevance context per-request.

        Pure Python because it walks the message envelope, not the
        compressed payload. The retired implementation lived inline on
        `SmartCrusher`; preserved here unchanged.
        """
        context_parts: list[str] = []
        user_message_count = 0

        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    context_parts.append(content)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text = block.get("text", "")
                            if text:
                                context_parts.append(text)

                user_message_count += 1
                if user_message_count >= 5:
                    break

            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg.get("tool_calls", []):
                    if isinstance(tc, dict):
                        # `tc.get("function", {})` returns None for an explicit
                        # {"function": null} (the default only applies to a
                        # missing key), and `.get` on None raises AttributeError,
                        # crashing apply(). Use the null-safe form the sibling
                        # `_build_tool_name_index` already uses (line ~118).
                        func = tc.get("function") or {}
                        args = func.get("arguments", "")
                        if isinstance(args, str) and args:
                            context_parts.append(args)

        return " ".join(context_parts)

    def _notify_observer(self, original_tokens: int, compressed_tokens: int) -> None:
        """Forward a compression event to the configured
        `CompressionObserver` (see `headroom.transforms.observability`).
        No-op when no observer is set; swallows observer exceptions at
        debug level so a buggy metrics impl doesn't break the
        compression that just succeeded.
        """
        if self._observer is None:
            return
        try:
            self._observer.record_compression(
                strategy="smart_crusher",
                original_tokens=original_tokens,
                compressed_tokens=compressed_tokens,
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("CompressionObserver raised (non-fatal): %s", e)

    def apply(
        self,
        messages: list[dict[str, Any]],
        tokenizer: Tokenizer,
        **kwargs: Any,
    ) -> TransformResult:
        """Transform-protocol entry point. Walks every tool/tool_result
        message, applies SmartCrusher to large enough payloads, and
        replaces the message content with `<crushed>\\n<digest_marker>`.

        Pure orchestration — the per-message compression delegates to
        Rust via `_smart_crush_content`.
        """
        tokens_before = tokenizer.count_messages(messages)
        result_messages = deep_copy_messages(messages)
        transforms_applied: list[str] = []
        markers_inserted: list[str] = []
        warnings: list[str] = []

        # F2.2: capture the per-request CompressionPolicy so
        # ``_record_to_toin`` can gate TOIN writes on
        # ``policy.toin_read_only``. Same one-liner pattern the
        # ContentRouter uses for ``_runtime_target_ratio``. ``None``
        # when the caller didn't pass a policy (e.g. legacy direct-
        # apply callers in tests) — ``_record_to_toin`` treats that
        # as "no gate", matching pre-F2.2 behaviour.
        self._runtime_compression_policy = kwargs.get("compression_policy")

        query_context = self._extract_context_from_messages(result_messages)
        crushed_count = 0
        frozen_message_count = kwargs.get("frozen_message_count", 0)

        crushed_tool_names: list[str] = []
        seen_tool_names: set[str] = set()
        tool_names_by_id = _build_tool_name_index(result_messages)

        def _record(tool_id: str | None) -> None:
            name = tool_names_by_id.get(tool_id or "")
            if name and name not in seen_tool_names:
                seen_tool_names.add(name)
                crushed_tool_names.append(name)

        for msg_idx, msg in enumerate(result_messages):
            if msg_idx < frozen_message_count:
                continue

            # OpenAI-style: top-level role=tool with string content.
            if msg.get("role") == "tool":
                # #1077: never re-compress headroom_retrieve results — they ARE
                # already-retrieved CCR content; compressing them again creates an
                # unresolvable retrieval loop.
                # ponytail: ceiling is tool_call_id lookup; if the id is missing we
                # compress (conservative: unknown tool names don't get a free pass).
                if is_tool_excluded(
                    tool_names_by_id.get(msg.get("tool_call_id") or "") or "",
                    (CCR_TOOL_NAME,),
                ):
                    continue
                content = msg.get("content", "")
                if isinstance(content, str):
                    tokens = tokenizer.count_text(content)
                    if tokens > self.config.min_tokens_to_crush:
                        crushed, was_modified, info = self._smart_crush_content(
                            content, query_context
                        )
                        if was_modified:
                            marker = create_tool_digest_marker(compute_short_hash(content))
                            msg["content"] = crushed + "\n" + marker
                            crushed_count += 1
                            _record(msg.get("tool_call_id"))
                            markers_inserted.append(marker)
                            if info:
                                transforms_applied.append(f"smart:{info}")
                            self._notify_observer(tokens, tokenizer.count_text(crushed))

            # Anthropic-style: content is a list of blocks; each tool_result
            # block has a string content field of its own.
            content = msg.get("content")
            if isinstance(content, list):
                for i, block in enumerate(content):
                    if not isinstance(block, dict) or block.get("type") != "tool_result":
                        continue
                    # #1077: skip headroom_retrieve results — compressing them
                    # would produce a new <<ccr:hash>> marker the agent cannot
                    # redeem (infinite retrieval loop).
                    # ponytail: ceiling is tool_use_id lookup; unknown ids pass through.
                    if is_tool_excluded(
                        tool_names_by_id.get(block.get("tool_use_id") or "") or "",
                        (CCR_TOOL_NAME,),
                    ):
                        continue
                    tool_content = block.get("content", "")
                    if not isinstance(tool_content, str):
                        continue
                    tokens = tokenizer.count_text(tool_content)
                    if tokens <= self.config.min_tokens_to_crush:
                        continue

                    crushed, was_modified, info = self._smart_crush_content(
                        tool_content, query_context
                    )
                    if was_modified:
                        marker = create_tool_digest_marker(compute_short_hash(tool_content))
                        content[i]["content"] = crushed + "\n" + marker
                        crushed_count += 1
                        _record(block.get("tool_use_id"))
                        markers_inserted.append(marker)
                        if info:
                            transforms_applied.append(f"smart:{info}")
                        self._notify_observer(tokens, tokenizer.count_text(crushed))

        if crushed_count > 0:
            transforms_applied.insert(
                0, _format_smart_crush_transform(crushed_count, crushed_tool_names)
            )

        tokens_after = tokenizer.count_messages(result_messages)

        return TransformResult(
            messages=result_messages,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            transforms_applied=transforms_applied,
            markers_inserted=markers_inserted,
            warnings=warnings,
        )


# ─── Convenience function ─────────────────────────────────────────────────


def smart_crush_tool_output(
    content: str,
    config: SmartCrusherConfig | None = None,
    ccr_config: CCRConfig | None = None,
    with_compaction: bool = True,
    lossless_only: bool | None = None,
) -> tuple[str, bool, str]:
    """Compress a single tool output. Returns `(crushed, was_modified, info)`.

    Convenience wrapper that builds a one-shot `SmartCrusher` per call.
    Defaults to the PR4 lossless-first behavior; pass
    `with_compaction=False` to exercise the legacy lossy-only path
    (still useful for retention-property tests).

    `lossless_only=True` forces strict lossless mode: the output is
    marker-free and byte-recoverable (no row drops, opaque blobs inline).
    """
    crusher = SmartCrusher(
        config=config,
        ccr_config=ccr_config,
        with_compaction=with_compaction,
        lossless_only=lossless_only,
    )
    return crusher._smart_crush_content(content)
