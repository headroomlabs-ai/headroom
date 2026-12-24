"""The small savings answer behind ``GET /stats/savings``.

``/stats`` carries about forty keys. An operator asking "what did Headroom
save" needs five numbers per window, so this reads the persisted savings
ledger (:class:`~headroom.proxy.savings_tracker.SavingsTracker`, the same
store behind ``/stats-lifetime``) and reports two windows: lifetime, as
persisted in the workspace, and since this process started, as lifetime minus
the snapshot taken at startup. Dollars are the ledger's own, priced per request
by its model (cache-aware); they are an estimate, and named so.
"""

from __future__ import annotations

from typing import Any


def _int(totals: dict[str, Any], key: str) -> int:
    value = totals.get(key)
    return int(value) if isinstance(value, (int, float)) else 0


def _usd(totals: dict[str, Any]) -> float:
    # Already includes the tool-definition dollars; `tool_schema_savings_usd`
    # is the same money shown on its own, so adding it would count it twice.
    raw = totals.get("compression_savings_usd")
    return float(raw) if isinstance(raw, (int, float)) else 0.0


def savings_window(
    totals: dict[str, Any], baseline: dict[str, Any] | None = None
) -> dict[str, Any]:
    """One window of savings from ledger ``lifetime`` totals.

    With *baseline* (the totals at process start) the window is the
    difference. Tokens saved counts message compression and tool definitions
    kept out of the context, the ``/stats`` headline.
    """
    base = baseline or {}
    requests = _int(totals, "requests") - _int(base, "requests")
    after = _int(totals, "total_input_tokens") - _int(base, "total_input_tokens")
    saved = (_int(totals, "tokens_saved") + _int(totals, "tool_tokens_saved")) - (
        _int(base, "tokens_saved") + _int(base, "tool_tokens_saved")
    )
    before = after + saved
    return {
        "requests": requests,
        "input_tokens_before": before,
        "input_tokens_after": after,
        "tokens_saved": saved,
        "savings_percent": round(100.0 * saved / before, 2) if before > 0 else 0.0,
        "estimated_usd_saved": round(_usd(totals) - _usd(base), 6),
    }


def savings_summary(
    totals: dict[str, Any],
    baseline: dict[str, Any],
    *,
    persisted: bool,
    condense: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The ``GET /stats/savings`` body. ``condense``: how plugin condensing
    went since start (:mod:`headroom.proxy.condense_outcomes`)."""
    return {
        "since_start": savings_window(totals, baseline),
        "lifetime": savings_window(totals),
        "lifetime_persisted": persisted,
        "condense_since_start": condense or {},
    }
