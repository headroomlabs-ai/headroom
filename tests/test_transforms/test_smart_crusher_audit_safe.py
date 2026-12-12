"""Audit-safe mode for SmartCrusher.crush_array_json (#1705).

`crush_array_json`'s row selection is purely statistical (variance,
anomaly, position) — it has no concept of "this row is a rare,
audit-relevant record that must stay visible in the prompt." A
compliance-significant row can be sampled out, or replaced by an
opaque `<<ccr:...>>` retrieval marker, exactly like any other row.

Audit-safe mode (`audit_safe=True` + `protected_patterns`) bolts
protection onto the existing Rust-backed compression without touching
the Rust selection logic: scan rows for pattern matches before
compression, then guarantee matched rows survive the compressed
output verbatim afterward — never dropped, never marker-only.

These tests exercise:
- Default (audit_safe=False) — zero behavior change, even if
  `protected_patterns` happens to be set.
- The splice-back mechanism directly (deterministic, doesn't depend on
  Rust's row-selection outcome for a given input).
- End-to-end through `crush_array_json` with a real lossy compression.
- The fail-closed / warn-and-ship-best-effort fork when verification
  still finds a shortfall after splicing.
- Loud failure on an invalid regex in `protected_patterns`.
"""

from __future__ import annotations

import json

import pytest


def _build_extension() -> None:
    try:
        from headroom._core import SmartCrusher  # noqa: F401
    except ImportError:
        pytest.skip(
            "headroom._core not built — run `bash scripts/build_rust_extension.sh`",
            allow_module_level=True,
        )


_build_extension()


def test_audit_safe_disabled_by_default_no_behavior_change() -> None:
    """`protected_patterns` set but `audit_safe` left at its False
    default → identical output to a crusher with no audit-safe config
    at all. The flag gates the whole feature, not just the presence of
    patterns."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    items = [{"id": i, "status": "ok"} for i in range(50)]
    items_json = json.dumps(items)

    baseline = SmartCrusher(SmartCrusherConfig(), with_compaction=False)
    configured_but_off = SmartCrusher(
        SmartCrusherConfig(protected_patterns=["ok"]), with_compaction=False
    )

    r1 = baseline.crush_array_json(items_json)
    r2 = configured_but_off.crush_array_json(items_json)

    assert r1["items"] == r2["items"]
    assert r1["ccr_hash"] == r2["ccr_hash"]
    assert r1["strategy_info"] == r2["strategy_info"]


def test_audit_safe_with_no_patterns_is_a_no_op() -> None:
    """`audit_safe=True` but `protected_patterns` empty/None → nothing
    to protect, output unchanged from the unguarded crusher."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    items = [{"id": i, "status": "ok"} for i in range(50)]
    items_json = json.dumps(items)

    baseline = SmartCrusher(SmartCrusherConfig(), with_compaction=False)
    audit_safe_no_patterns = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=None),
        with_compaction=False,
    )

    r1 = baseline.crush_array_json(items_json)
    r2 = audit_safe_no_patterns.crush_array_json(items_json)

    assert r1["items"] == r2["items"]
    assert r1["ccr_hash"] == r2["ccr_hash"]


def test_splice_back_restores_a_dropped_protected_row() -> None:
    """Direct unit test of `_apply_audit_safe_protection`: given a
    `result["items"]` that's missing a protected row (as if the Rust
    row-drop path had sampled it out), the method appends it back and
    reports no loss.

    Deterministic — doesn't depend on Rust's actual sampling decision
    for a given input, only on the splice/verify logic this PR adds.
    """
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["AUDIT_FLAG"]),
        with_compaction=False,
    )

    protected_row = {"id": 7, "note": "AUDIT_FLAG: rare compliance event"}
    kept_without_protected = [{"id": i, "status": "ok"} for i in range(5)]
    fake_result = {
        "items": json.dumps(kept_without_protected),
        "ccr_hash": "deadbeefcafe",
        "dropped_summary": "<<ccr:deadbeefcafe 10_rows_offloaded>>",
        "strategy_info": "smart_sample",
        "compacted": None,
        "compaction_kind": None,
    }

    # The source holds the ten rows the marker says were offloaded, so rows really
    # are still dropped after the protected one returns; were every row back, the
    # input would be returned instead (see the full-restoration tests below).
    dropped = [{"id": i, "status": "ok"} for i in range(5, 15)]
    out = crusher._apply_audit_safe_protection(
        [protected_row],
        json.dumps(kept_without_protected + dropped + [protected_row]),
        fake_result,
    )

    kept = json.loads(out["items"])
    assert protected_row in kept
    assert len(kept) == len(kept_without_protected) + 1
    # Everything else about the result (ccr_hash, marker) is untouched —
    # splicing doesn't erase the CCR pointer for the rows that really
    # were dropped, it only guarantees the protected one is inline too.
    assert out["ccr_hash"] == "deadbeefcafe"


def test_audit_safe_preserves_protected_rows_end_to_end() -> None:
    """Full path through `crush_array_json`: a real lossy compression
    runs, and every protected row is present in the output afterward,
    regardless of what the statistical row-selection decided on its
    own."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    background = [{"id": i, "status": "ok"} for i in range(60)]
    protected_rows = [
        {"id": 25, "status": "ok", "note": "AUDIT_FLAG: rare compliance event A"},
        {"id": 35, "status": "ok", "note": "AUDIT_FLAG: rare compliance event B"},
    ]
    items = (
        background[:25]
        + [protected_rows[0]]
        + background[25:35]
        + [protected_rows[1]]
        + background[35:]
    )
    items_json = json.dumps(items)

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["AUDIT_FLAG"]),
        with_compaction=False,
    )
    result = crusher.crush_array_json(items_json)
    kept = json.loads(result["items"])

    for row in protected_rows:
        assert row in kept, f"protected row missing from compressed output: {row!r}"
    # The array as a whole still compressed — audit-safe protection
    # isn't a blanket opt-out of compression, only a guarantee for the
    # specific protected rows.
    assert len(kept) < len(items)


def test_audit_safe_fails_closed_when_verification_still_finds_loss(monkeypatch) -> None:
    """Defensive path: if the post-splice verification still finds a
    shortfall (simulated here — normal splicing always succeeds, so we
    force the mismatch by making `_canon` non-idempotent), and
    `fail_closed_on_protected_loss=True` (the default), the whole
    array is returned unmodified instead of shipping a result with
    fewer protected-row matches than the input had."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["AUDIT_FLAG"]),
        with_compaction=False,
    )

    # Force every `_canon` call to return a fresh, never-repeating
    # value so the Counter-based matching in both the splice and the
    # verify phase can never line up — modeling an internal
    # inconsistency the verification step exists to catch.
    counter = iter(range(10_000))
    monkeypatch.setattr(
        SmartCrusher, "_canon", staticmethod(lambda item: f"unique-{next(counter)}")
    )

    protected_row = {"id": 1, "note": "AUDIT_FLAG"}
    items_json = json.dumps([protected_row])
    fake_result = {
        "items": json.dumps([]),
        "ccr_hash": "aaaa",
        "dropped_summary": "<<ccr:aaaa 1_rows_offloaded>>",
        "strategy_info": "smart_sample",
        "compacted": None,
        "compaction_kind": None,
    }

    out = crusher._apply_audit_safe_protection([protected_row], items_json, fake_result)

    assert out["items"] == items_json
    assert out["ccr_hash"] is None
    assert out["strategy_info"] == "audit_safe:fail_closed"


def test_audit_safe_ships_best_effort_when_fail_closed_disabled(monkeypatch) -> None:
    """Same forced-mismatch scenario, but `fail_closed_on_protected_loss
    =False` — ship the spliced best-effort result (with a logged
    warning) instead of refusing to compress."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(
        SmartCrusherConfig(
            audit_safe=True,
            protected_patterns=["AUDIT_FLAG"],
            fail_closed_on_protected_loss=False,
        ),
        with_compaction=False,
    )

    counter = iter(range(10_000))
    monkeypatch.setattr(
        SmartCrusher, "_canon", staticmethod(lambda item: f"unique-{next(counter)}")
    )

    protected_row = {"id": 1, "note": "AUDIT_FLAG"}
    items_json = json.dumps([protected_row])
    fake_result = {
        "items": json.dumps([]),
        "ccr_hash": "aaaa",
        "dropped_summary": "<<ccr:aaaa 1_rows_offloaded>>",
        "strategy_info": "smart_sample",
        "compacted": None,
        "compaction_kind": None,
    }

    out = crusher._apply_audit_safe_protection([protected_row], items_json, fake_result)

    # Best-effort: the splice phase still ran and appended the
    # protected row (splicing itself doesn't depend on `_canon` being
    # idempotent across calls — only the *verification* mismatch is
    # forced), so the row is present even though the strategy wasn't
    # replaced with the fail-closed sentinel.
    assert out["strategy_info"] != "audit_safe:fail_closed"
    kept = json.loads(out["items"])
    assert protected_row in kept


def test_invalid_protected_pattern_raises() -> None:
    """A regex that fails to compile is a caller bug and must raise
    loudly at construction time — silently treating it as "nothing
    protected" would defeat the point of audit-safe mode."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    with pytest.raises(ValueError, match="invalid protected_patterns regex"):
        SmartCrusher(
            SmartCrusherConfig(audit_safe=True, protected_patterns=["("]),
            with_compaction=False,
        )


# ─── Production path: _smart_crush_content / apply() ───────────────────────
#
# `crush_array_json` is a convenience API used by tests and the CCR
# retrieval flow. The path `apply()` actually calls for every compressed
# tool/tool_result message is `_smart_crush_content`. Audit-safe mode has
# to hold on that path too, or it would only ever protect a code path
# real traffic never exercises.


def test_smart_crush_content_preserves_protected_rows_end_to_end() -> None:
    """Real lossy compression via `_smart_crush_content` (the method
    `apply()` calls) still surfaces every protected row afterward."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    background = [{"id": i, "status": "ok"} for i in range(60)]
    protected_rows = [
        {"id": 25, "status": "ok", "note": "AUDIT_FLAG: rare compliance event A"},
        {"id": 35, "status": "ok", "note": "AUDIT_FLAG: rare compliance event B"},
    ]
    items = (
        background[:25]
        + [protected_rows[0]]
        + background[25:35]
        + [protected_rows[1]]
        + background[35:]
    )
    content = json.dumps(items)

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["AUDIT_FLAG"]),
        with_compaction=False,
    )
    crushed, was_modified, info = crusher._smart_crush_content(content)

    assert was_modified
    kept = json.loads(crushed)
    for row in protected_rows:
        assert row in kept, f"protected row missing from _smart_crush_content output: {row!r}"


def test_apply_preserves_protected_rows_in_tool_message() -> None:
    """Full `Transform.apply()` path: a tool message with a large JSON
    array containing protected rows gets compressed, and the resulting
    message content (before the digest marker) still contains every
    protected row. This is the exact code path the real proxy runs for
    every tool output — proof audit-safe mode isn't test-only plumbing."""
    from headroom import OpenAIProvider, Tokenizer
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    background = [{"id": i, "status": "ok"} for i in range(60)]
    protected_rows = [
        {"id": 25, "status": "ok", "note": "AUDIT_FLAG: rare compliance event A"},
        {"id": 35, "status": "ok", "note": "AUDIT_FLAG: rare compliance event B"},
    ]
    items = (
        background[:25]
        + [protected_rows[0]]
        + background[25:35]
        + [protected_rows[1]]
        + background[35:]
    )
    content = json.dumps(items)

    crusher = SmartCrusher(
        SmartCrusherConfig(
            audit_safe=True, protected_patterns=["AUDIT_FLAG"], min_tokens_to_crush=10
        ),
        with_compaction=False,
    )
    messages = [
        {"role": "user", "content": "check the results"},
        {"role": "assistant", "tool_calls": [{"id": "t1", "function": {"name": "query"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": content},
    ]

    provider = OpenAIProvider()
    tokenizer = Tokenizer(provider.get_token_counter("gpt-4o"), "gpt-4o")
    result = crusher.apply(messages, tokenizer)

    tool_message = result.messages[-1]
    assert tool_message["role"] == "tool"
    # Content is `<crushed>\n<digest_marker>` — strip the marker line.
    crushed_body = tool_message["content"].rsplit("\n", 1)[0]
    kept = json.loads(crushed_body)
    for row in protected_rows:
        assert row in kept, f"protected row missing from apply() output: {row!r}"
    assert len(kept) < len(items)


def test_content_protection_falls_back_to_pattern_count_for_non_array_output() -> None:
    """Direct unit test of `_apply_audit_safe_protection_to_content`'s
    non-list branch: when `crushed` isn't a JSON array (e.g. a
    lossless CSV/table render, or an opaque marker string), there's no
    row structure to splice into, so verification counts protected
    pattern matches in the raw text instead. A drop in match count
    still fails closed."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["AUDIT_FLAG"]),
        with_compaction=False,
    )

    protected_row = {"id": 1, "note": "AUDIT_FLAG"}
    original_content = json.dumps([protected_row, {"id": 2, "note": "fine"}])
    # Simulate a lossless render that dropped the marker text entirely.
    crushed_without_marker = "id,note\n2,fine"

    out_text, was_modified, info = crusher._apply_audit_safe_protection_to_content(
        [protected_row], original_content, crushed_without_marker, True, "lossless:table"
    )

    assert out_text == original_content
    assert was_modified is False
    assert info == "audit_safe:fail_closed"


def test_content_protection_no_op_when_pattern_count_preserved() -> None:
    """Non-list `crushed` output that still contains every protected
    pattern occurrence is left untouched — the fallback only fires on
    an actual count decrease."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["AUDIT_FLAG"]),
        with_compaction=False,
    )

    protected_row = {"id": 1, "note": "AUDIT_FLAG"}
    original_content = json.dumps([protected_row])
    crushed_with_marker = "id,note\n1,AUDIT_FLAG"

    out_text, was_modified, info = crusher._apply_audit_safe_protection_to_content(
        [protected_row], original_content, crushed_with_marker, True, "lossless:table"
    )

    assert out_text == crushed_with_marker
    assert was_modified is True
    assert info == "lossless:table"


@pytest.mark.parametrize("pattern", ["Kraków", "错误", "Zürich"])
def test_protected_patterns_match_non_ascii_text(pattern: str) -> None:
    """Patterns are matched against the characters, not `\\uXXXX` escapes.
    Tool output keeps UTF-8, so a non-ASCII pattern must find its row, and
    the row must survive a real lossy crush that samples it out otherwise."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    cities = ["Berlin", "Paris", "Madrid", "Rome", "Vienna", "Oslo", "Lisbon", "Prague"]
    items = [{"id": i, "city": cities[i % 8], "ms": (i * 37) % 999} for i in range(600)]
    items[437]["city"] = pattern
    content = json.dumps(items, ensure_ascii=False)

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=[pattern]),
        with_compaction=False,
    )
    assert crusher._scan_protected_rows(content) == [items[437]]

    crushed, was_modified, _info = crusher._smart_crush_content(content)

    assert was_modified
    kept = json.loads(crushed)
    assert items[437] in kept
    assert len(kept) < len(items)


def _heartbeat_rows() -> list[dict]:
    return [
        {"id": i, "account": f"acct-{i % 5}", "status": "ok", "msg": "heartbeat"}
        for i in range(300)
    ]


def test_crush_preserves_protected_rows_on_the_router_path() -> None:
    """`crush()` is what ContentRouter calls, never `_smart_crush_content()`.
    With a high `lossless_min_savings_ratio` the row-drop path runs, and every
    protected row must still be in the output, like on the `apply()` path."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    content = json.dumps(_heartbeat_rows())
    expected = [r for r in _heartbeat_rows() if "acct-3" in json.dumps(r)]

    def config(audit_safe: bool) -> SmartCrusherConfig:
        return SmartCrusherConfig(
            audit_safe=audit_safe,
            protected_patterns=["acct-3"],
            lossless_min_savings_ratio=0.99,
        )

    unprotected = SmartCrusher(config(False)).crush(content)
    assert unprotected.was_modified
    assert unprotected.compressed.count("acct-3") < len(expected)  # rows really are dropped

    result = SmartCrusher(config(True)).crush(content)

    assert result.was_modified
    kept = json.loads(result.compressed)
    for row in expected:
        assert row in kept, f"protected row missing from crush() output: {row!r}"
    assert len(result.compressed) < len(content)


def test_crush_audit_safe_fails_closed_when_verification_finds_loss(monkeypatch) -> None:
    """If protected rows still cannot be accounted for after splicing, `crush()`
    returns the input unmodified, the same fork `_smart_crush_content()` takes."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(
        SmartCrusherConfig(
            audit_safe=True,
            protected_patterns=["acct-3"],
            lossless_min_savings_ratio=0.99,
        )
    )
    monkeypatch.setattr(
        SmartCrusher, "_splice_missing_protected", lambda self, protected, kept: (kept, 1)
    )
    content = json.dumps(_heartbeat_rows())

    result = crusher.crush(content)

    assert result.compressed == content
    assert result.was_modified is False
    assert result.strategy == "audit_safe:fail_closed"


def test_crush_without_audit_safe_is_unchanged_by_protected_patterns() -> None:
    """`protected_patterns` alone (audit_safe left False) must not change `crush()`."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    content = json.dumps(_heartbeat_rows())
    plain = SmartCrusherConfig(lossless_min_savings_ratio=0.99)
    with_patterns = SmartCrusherConfig(
        protected_patterns=["acct-3"], lossless_min_savings_ratio=0.99
    )

    assert SmartCrusher(plain).crush(content) == SmartCrusher(with_patterns).crush(content)


def test_default_pipeline_keeps_protected_rows_in_tool_message() -> None:
    """HeadroomConfig -> default TransformPipeline -> ContentRouter -> `crush()`."""
    from headroom.config import HeadroomConfig
    from headroom.providers.openai import OpenAIProvider
    from headroom.transforms.pipeline import TransformPipeline
    from headroom.transforms.smart_crusher import SmartCrusherConfig

    class _Counter:
        def count_text(self, text: str) -> int:
            return len(text) // 4

        def count_message(self, message: dict) -> int:
            return self.count_text(json.dumps(message))

        def count_messages(self, messages: list[dict]) -> int:
            return sum(self.count_message(m) for m in messages)

    class _Provider(OpenAIProvider):
        def get_token_counter(self, model: str) -> _Counter:  # type: ignore[override]
            return _Counter()

    config = HeadroomConfig()
    config.smart_crusher = SmartCrusherConfig(
        audit_safe=True, protected_patterns=["acct-3"], lossless_min_savings_ratio=0.99
    )
    call = {"id": "c1", "type": "function", "function": {"name": "q", "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "show the events"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps(_heartbeat_rows())},
        *[{"role": r, "content": "x"} for r in ("assistant", "user", "assistant", "user")],
    ]

    out = TransformPipeline(config=config, provider=_Provider()).apply(
        messages, "gpt-4o-mini", model_limit=128000
    )

    content = out.messages[2]["content"]
    assert content.count("acct-3") == 60


def test_crush_keeps_restored_protected_rows_in_source_order() -> None:
    """A protected row sampled out of the middle comes back in its source slot,
    not after the retained rows; Rust's `_ccr_dropped` sentinel stays last."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    config = SmartCrusherConfig(
        audit_safe=True, protected_patterns=["acct-3"], lossless_min_savings_ratio=0.99
    )
    kept = json.loads(SmartCrusher(config).crush(json.dumps(_heartbeat_rows())).compressed)

    rows = [r for r in kept if "id" in r]
    assert [r["id"] for r in rows] == sorted(r["id"] for r in rows)
    assert sum(r["account"] == "acct-3" for r in rows) == 60
    assert list(kept[-1]) == ["_ccr_dropped"]


def test_crush_does_not_duplicate_a_protected_record_with_compacted_nested_rows() -> None:
    """Short top-level array: Rust keeps every record and only compacts the
    nested event tables. The protected record must appear once, verbatim,
    in its own position, in strict lossless mode too."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    def events() -> list[dict]:
        return [{"ts": i, "kind": "login", "ok": True, "ip": "10.0.0.1"} for i in range(300)]

    records = [{"account": "ACCT-A", "events": events()}, {"account": "ACCT-B", "events": events()}]
    crusher = SmartCrusher(SmartCrusherConfig(audit_safe=True, protected_patterns=["ACCT-A"]))

    for lossless_only in (None, True):
        result = crusher.crush(json.dumps(records), lossless_only=lossless_only)

        out = json.loads(result.compressed)
        assert [r["account"] for r in out] == ["ACCT-A", "ACCT-B"]
        assert out[0] == records[0]
        assert out[1]["events"] != records[1]["events"]  # the unprotected one is still compacted


def test_restore_protected_inserts_dropped_row_between_its_neighbours() -> None:
    """Direct unit test: dropped protected rows return at their source index,
    duplicates are counted per occurrence, sentinels keep their end."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["FLAG"]), with_compaction=False
    )
    flag = {"id": 2, "note": "FLAG"}
    source = [{"id": 0}, {"id": 1}, flag, {"id": 3}, flag, {"id": 5}]
    sentinel = {"_ccr_dropped": "<<ccr:abc 3_rows_offloaded>>"}

    restored = crusher._restore_protected_in_source_order(
        source, [{"id": 0}, {"id": 3}, {"id": 5}, sentinel]
    )

    assert restored == [{"id": 0}, flag, {"id": 3}, flag, {"id": 5}, sentinel]
    # everything dropped: the sentinel follows the restored rows
    assert crusher._restore_protected_in_source_order(source, [sentinel]) == [flag, flag, sentinel]


def test_crush_keeps_a_compacted_nested_table_at_its_array_position() -> None:
    """Rust compacts the nested table between two unchanged entries into a
    string in place; restoring the protected entry must not push it behind
    the entries that follow, in strict lossless mode too."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    table = [{"ts": i, "kind": "login", "ok": True, "ip": "10.0.0.1"} for i in range(300)]
    crusher = SmartCrusher(SmartCrusherConfig(audit_safe=True, protected_patterns=["FLAG"]))

    for source in (["FLAG", table, "END"], [{"k": "FLAG"}, table, {"k": "END"}]):
        for lossless_only in (None, True):
            out = json.loads(
                crusher.crush(json.dumps(source), lossless_only=lossless_only).compressed
            )
            assert out[0] == source[0]
            assert isinstance(out[1], str)  # the compacted table, still second
            assert out[2] == source[2]


def _table() -> list[dict]:
    return [{"ts": i, "kind": "login", "ok": True, "ip": "10.0.0.1"} for i in range(300)]


def test_crush_keeps_a_compacted_stringified_table_at_its_array_position() -> None:
    """A stringified table is rewritten string-to-string in its own slot. The
    protected-row restore must keep every entry where Rust left it: the output
    equals the unprotected crush, for the table first, between, or last."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    table = json.dumps(_table())
    plain = SmartCrusher(SmartCrusherConfig())
    crusher = SmartCrusher(SmartCrusherConfig(audit_safe=True, protected_patterns=["FLAG"]))

    for source in (
        ["FLAG", table, "END"],
        [table, "FLAG", table],
        [table, "FLAG"],
        ["FLAG", table, "mid", table],
    ):
        for lossless_only in (None, True):
            content = json.dumps(source)
            out = json.loads(crusher.crush(content, lossless_only=lossless_only).compressed)
            expected = json.loads(plain.crush(content, lossless_only=lossless_only).compressed)
            assert out == expected
            assert [isinstance(e, str) and e != s for e, s in zip(out, source, strict=True)] == [
                s == table for s in source
            ]


def test_crush_keeps_records_with_a_nested_stringified_table_in_place() -> None:
    """Records whose field holds a stringified table, alone and next to a bare
    stringified table: the protected record returns verbatim in its slot, every
    other entry is exactly what Rust produced."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    table = json.dumps(_table())
    plain = SmartCrusher(SmartCrusherConfig())
    crusher = SmartCrusher(SmartCrusherConfig(audit_safe=True, protected_patterns=["FLAG"]))
    flagged = {"id": 2, "log": table, "note": "FLAG"}

    for source in (
        [{"id": 1, "log": table}, flagged, {"id": 3, "log": table}],
        [{"id": 1, "log": table}, flagged, table, {"id": 4, "log": table}],
    ):
        for lossless_only in (None, True):
            content = json.dumps(source)
            out = json.loads(crusher.crush(content, lossless_only=lossless_only).compressed)
            expected = json.loads(plain.crush(content, lossless_only=lossless_only).compressed)
            expected[1] = flagged
            assert out == expected
            assert out[0]["log"] != table


def test_restore_protected_fails_closed_when_positions_cannot_be_established() -> None:
    """Neither a positional rewrite nor a subsequence of the source (reordered
    rows, an entry of another kind, extra rows): never guess, report `None`."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["FLAG"]), with_compaction=False
    )
    source = [{"id": 0}, {"id": 1, "note": "FLAG"}, {"id": 2}]

    assert crusher._restore_protected_in_source_order(source, [{"id": 2}, {"id": 0}]) is None
    assert crusher._restore_protected_in_source_order(source, [{"id": 0}, 7, {"id": 2}]) is None
    assert crusher._restore_protected_in_source_order(source, [*source, {"id": 3}]) is None
    # still resolvable: a plain subsequence and an untouched copy
    assert crusher._restore_protected_in_source_order(source, [{"id": 0}, {"id": 2}]) == source
    assert crusher._restore_protected_in_source_order(source, list(source)) == source


def test_crush_fails_closed_without_logging_row_text(monkeypatch, caplog) -> None:
    """When the kept rows cannot be placed, `crush()` returns the input
    unmodified and the debug line carries counts only, never row text."""
    import logging
    from types import SimpleNamespace

    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(SmartCrusherConfig(audit_safe=True, protected_patterns=["SECRET-ROW"]))
    source = [{"id": i, "note": "SECRET-ROW" if i == 1 else "x"} for i in range(4)]
    content = json.dumps(source)
    swapped = json.dumps([source[2], source[0], source[3]])
    monkeypatch.setattr(
        crusher,
        "_rust",
        SimpleNamespace(
            crush=lambda *_a: SimpleNamespace(
                compressed=swapped, original=content, was_modified=True, strategy="stub"
            )
        ),
    )

    with caplog.at_level(logging.DEBUG, logger="headroom.transforms.smart_crusher"):
        result = crusher.crush(content)

    assert result.compressed == content
    assert result.was_modified is False
    assert result.strategy == "audit_safe:fail_closed"
    assert "SECRET-ROW" not in caplog.text


# ─── Records that merely look like Rust's metadata entries ───────────────
#
# Rust's own metadata is a one-key `{"_ccr_dropped": "<<ccr:...>>"}` at the end
# and a one-key `{"_constant_fields": {...}}` at the front. A record of the
# caller's data may carry the same keys; it is payload, and must come back once.


def _events() -> list[dict]:
    return [{"ts": i, "kind": "login", "ok": True, "ip": "10.0.0.1"} for i in range(300)]


def _canon(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _metadata_shaped_sources() -> dict[str, tuple[list, int]]:
    """Source arrays (and the index of the protected record) whose edge record
    carries a metadata-shaped key; every record holds a nested table Rust
    compacts in place, so the edge entry Rust returns differs from the source."""
    flag = {"note": "FLAG", "events": _events()}
    return {
        "last-ccr_dropped-bool": (
            [{"id": 1}, {"_ccr_dropped": False, **flag}],
            1,
        ),
        "last-ccr_dropped-text": (
            [{"id": 1}, {"_ccr_dropped": "<<ccr:0123456789ab 4_rows_offloaded>>", **flag}],
            1,
        ),
        "first-ccr_dropped": ([{"_ccr_dropped": False, **flag}, {"id": 2}], 0),
        "first-constant_fields-two-records": ([{"_constant_fields": flag}, {"id": 2}], 0),
        "first-constant_fields-payload": (
            [{"_constant_fields": flag}, {"id": 2}, {"id": 3}],
            0,
        ),
        "last-constant_fields-payload": (
            [{"id": 1}, {"id": 2}, {"_constant_fields": flag}],
            2,
        ),
        "both-edges": (
            [{"_constant_fields": flag}, {"id": 2}, {"_ccr_dropped": False, **flag}],
            0,
        ),
    }


@pytest.mark.parametrize("name", list(_metadata_shaped_sources()))
@pytest.mark.parametrize("lossless_only", [None, True])
def test_crush_keeps_a_protected_record_with_a_metadata_shaped_key_once(
    name: str, lossless_only: bool | None
) -> None:
    """A protected record whose own field is `_ccr_dropped` or `_constant_fields`
    is a record, not Rust metadata: the output has one entry per source record,
    the protected record verbatim exactly once, or the input is kept as it was
    (fail closed), never a duplicate or a drop."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    source, at = _metadata_shaped_sources()[name]
    content = json.dumps(source)
    crusher = SmartCrusher(SmartCrusherConfig(audit_safe=True, protected_patterns=["FLAG"]))

    result = crusher.crush(content, lossless_only=lossless_only)

    out = json.loads(result.compressed)
    assert isinstance(out, list)
    assert len(out) == len(source)
    protected = [i for i, row in enumerate(source) if "FLAG" in _canon(row)]
    assert protected  # the fixture protects at least the record under test
    for i in protected:
        assert [_canon(r) for r in out].count(_canon(source[i])) == 1
    assert _canon(out[at]) == _canon(source[at])  # still in its own slot


def test_crush_with_a_metadata_shaped_edge_still_compacts_the_unprotected_rows() -> None:
    """Treating the edge record as payload must not switch compression off for
    the records around it (the two-record case from review: expected two)."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    flag = {"_ccr_dropped": False, "note": "FLAG", "events": _events()}
    source = [{"id": 1, "events": _events()}, flag]
    crusher = SmartCrusher(SmartCrusherConfig(audit_safe=True, protected_patterns=["FLAG"]))

    for lossless_only in (None, True):
        out = json.loads(crusher.crush(json.dumps(source), lossless_only=lossless_only).compressed)
        assert len(out) == 2
        assert out[1] == flag
        assert out[0]["events"] != source[0]["events"]  # compacted, as without audit-safe


def test_restore_protected_reads_only_the_exact_rust_metadata_as_metadata() -> None:
    """Direct unit test of the discriminator: Rust's real drop sentinel and real
    `_constant_fields` entry keep their ends; a protected record that merely
    carries those keys is restored once, in its own slot."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["FLAG"]), with_compaction=False
    )
    restore = crusher._restore_protected_in_source_order
    flag = {"id": 1, "note": "FLAG", "c": "k"}

    # Rust's own shapes
    source = [{"id": 0, "c": "k"}, flag, {"id": 2, "c": "k"}]
    tail = {"_ccr_dropped": "<<ccr:0123456789ab 1_rows_offloaded>>"}
    assert restore(source, [source[0], source[2], tail]) == [*source, tail]
    lead = {"_constant_fields": {"c": "k"}}
    assert restore(source, [lead, {"id": 0}, {"id": 2}]) == [lead, {"id": 0}, flag, {"id": 2}]

    # a protected record carrying the same keys, rewritten in place by Rust
    last = {"_ccr_dropped": False, "note": "FLAG", "log": "raw"}
    assert restore([{"id": 0}, last], [{"id": 0}, {**last, "log": "[compacted]"}]) == [
        {"id": 0},
        last,
    ]
    first = {"_constant_fields": {"note": "FLAG", "log": "raw"}}
    rewritten = {"_constant_fields": {"note": "FLAG", "log": "[compacted]"}}
    rows = [{"id": 1}, {"id": 2}]
    assert restore([first, *rows], [rewritten, *rows]) == [first, *rows]
    # lookalikes are never metadata: extra key, non-marker text, empty constants
    for odd in (
        {"_ccr_dropped": "<<ccr:0123456789ab 1_rows_offloaded>>", "id": 9},
        {"_ccr_dropped": "plain text"},
        {"_constant_fields": {}},
    ):
        src = [{"id": 0}, flag, {"id": 2}, odd]
        assert restore(src, [*src[:3], {**odd, "x": 1}]) is None  # not a rewrite of `odd`
        assert restore(src, list(src)) == src


def test_restore_protected_fails_closed_when_an_edge_entry_reads_two_ways() -> None:
    """A protected source row shaped exactly like Rust's drop sentinel, with a
    kept last entry shaped the same but different: it is either that row
    rewritten in place (two entries) or Rust's sentinel after a dropped row
    (three). Both fit, they place the rows differently, so: `None`."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["rows_offloaded"]),
        with_compaction=False,
    )
    row = {"id": 0}
    lookalike = {"_ccr_dropped": "<<ccr:aaaaaaaaaaaa 1_rows_offloaded>>"}
    other = {"_ccr_dropped": "<<ccr:bbbbbbbbbbbb 1_rows_offloaded>>"}

    assert crusher._restore_protected_in_source_order([row, lookalike], [row, other]) is None


def _log_lines() -> list[str]:
    """Nine equal-length log strings, the fifth the only non-error one."""
    lines = [f"error {i:04d} xxxxxxxx" for i in range(9)]
    lines[4] = "ready 0004 xxxxxxxx"
    return lines


def test_crush_keeps_log_compression_when_one_interior_string_is_dropped() -> None:
    """Rust drops one string and appends one scalar drop sentinel, so the output
    is as long as the source. The sentinel is metadata, never the protected last
    string's rewrite: the compressed result ships with that line verbatim."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    lines = _log_lines()
    content = json.dumps(lines)
    plain = json.loads(
        SmartCrusher(SmartCrusherConfig(max_items_after_crush=3)).crush(content).compressed
    )
    assert len(plain) == len(lines)  # the shape this regression needs
    assert "ready 0004 xxxxxxxx" not in plain and "more items" in plain[-1]

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["0008"], max_items_after_crush=3)
    )
    result = crusher.crush(content)
    assert result.strategy != "audit_safe:fail_closed"
    out = json.loads(result.compressed)
    assert out == plain
    assert out.count(lines[-1]) == 1
    assert out[-1].startswith("… 1 more items <<ccr:")


def test_restore_protected_places_a_dropped_log_line_before_the_scalar_drop_sentinel() -> None:
    """Placement, unit level: the protected line Rust dropped returns verbatim at
    its source position and the scalar drop sentinel stays last. (End to end, a
    restored line that was the only one dropped now returns the input; see the
    next test. The placement still matters whenever something else stays dropped.)"""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    lines = _log_lines()
    marker = "… 1 more items <<ccr:0123456789ab 1_items_offloaded>>"
    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["ready"]), with_compaction=False
    )

    kept = [*lines[:4], *lines[5:], marker]
    restored = crusher._restore_protected_in_source_order(lines, kept)
    assert restored == [*lines, marker]
    assert crusher._restores_every_source_row(lines, restored)

    # a second line stays offloaded: the marker still describes something real
    kept = [*lines[:3], *lines[5:], marker]
    restored = crusher._restore_protected_in_source_order(lines, kept)
    assert restored == [*lines[:3], lines[4], *lines[5:], marker]
    assert not crusher._restores_every_source_row(lines, restored)


def test_crush_returns_the_input_when_the_only_dropped_log_line_is_restored() -> None:
    """Rust drops one of nine log lines and appends a scalar marker for it. The
    protected line is that one: every source line is back inline, so the marker
    would point at nothing and the output would be larger than the input. The
    input comes back byte for byte, unmodified, through every entry point."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    lines = _log_lines()
    content = json.dumps(lines, separators=(",", ":"))
    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["ready"], max_items_after_crush=3)
    )

    result = crusher.crush(content)
    assert result.compressed == content
    assert not result.was_modified
    assert result.strategy != "audit_safe:fail_closed"

    assert crusher._smart_crush_content(content) == (content, False, "passthrough")


def test_crush_returns_the_input_when_every_dropped_record_is_restored() -> None:
    """Dict rows: every dropped row matches the pattern, so all 300 come back and
    only Rust's drop marker (and, factoring constants, its constants lead) is
    left. That is not compression: the input is returned, `crush_array_json`
    included, with no hash to retrieve."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    rows = _heartbeat_rows()
    content = json.dumps(rows)

    for factor in (False, True):
        crusher = SmartCrusher(
            SmartCrusherConfig(
                audit_safe=True,
                protected_patterns=["heartbeat"],
                lossless_min_savings_ratio=0.99,
                factor_out_constants=factor,
            )
        )
        result = crusher.crush(content)
        assert result.compressed == content
        assert not result.was_modified
        assert crusher._smart_crush_content(content) == (content, False, "passthrough")

        direct = crusher.crush_array_json(content)
        assert direct["items"] == content
        assert direct["ccr_hash"] is None


def test_crush_keeps_the_marker_while_a_protected_row_leaves_others_dropped() -> None:
    """The no-op rule is for full restoration only: with other rows still offloaded
    the marker stays, last, and the result is still smaller than the input."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    content = json.dumps(_heartbeat_rows())
    crusher = SmartCrusher(
        SmartCrusherConfig(
            audit_safe=True, protected_patterns=["acct-3"], lossless_min_savings_ratio=0.99
        )
    )
    result = crusher.crush(content)

    assert result.was_modified
    assert len(result.compressed) < len(content)
    assert json.loads(result.compressed)[-1]["_ccr_dropped"].startswith("<<ccr:")


def test_scalar_drop_sentinel_is_never_a_same_slot_string_rewrite() -> None:
    """Only Rust's exact scalar marker is excluded; a stringified table is still
    rewritten string-to-string in place, and an unchanged string still fits."""
    from headroom.transforms.smart_crusher import SmartCrusher

    marker = "… 1 more items <<ccr:0123456789ab 1_items_offloaded>>"
    fits = SmartCrusher._is_positional_rewrite
    assert not fits(marker, "error 0008 xxxxxxxx")
    assert not fits(marker, ["nested"])
    assert fits(marker, marker)  # the source entry itself is not metadata
    assert fits("[compacted table]", json.dumps(_table()))
    assert fits("… 1 more items <<ccr:plain text>>", "error 0008 xxxxxxxx")  # not Rust's marker


def test_crush_keeps_compression_of_a_nullable_factored_column() -> None:
    """Rust's analyzer counts JSON null and the string "None" as one value, takes
    the first non-null one as the constant and strips only exactly equal values.
    That metadata is real: compression survives and the protected rows return
    verbatim, the null one keeping its own `owner`."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    rows = [{"id": i, "kind": "heartbeat", "owner": "None"} for i in range(40)]
    rows[7]["owner"] = None
    content = json.dumps(rows)
    cfg = {
        "factor_out_constants": True,
        "lossless_min_savings_ratio": 0.99,
        "max_items_after_crush": 8,
    }
    plain = json.loads(SmartCrusher(SmartCrusherConfig(**cfg)).crush(content).compressed)
    assert plain[0] == {"_constant_fields": {"kind": "heartbeat", "owner": "None"}}

    crusher = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=[r'"id": (7|20),'], **cfg)
    )
    result = crusher.crush(content)
    assert result.strategy != "audit_safe:fail_closed"
    out = json.loads(result.compressed)
    assert out[0] == plain[0]
    assert out.count(rows[7]) == 1 and out.count(rows[20]) == 1
    assert out.index(rows[7]) < out.index(rows[20])
    assert len(out) < len(rows)


def test_constants_fit_follows_rusts_notion_of_a_constant_column() -> None:
    """`_constants_fit` accepts what Rust's analyzer treats as constant (one
    string form across every object row, the first non-null value as the
    constant) and rejects anything else."""
    from headroom.transforms.smart_crusher import SmartCrusher

    fit = SmartCrusher._constants_fit
    rows = lambda *vals: [{"id": i, "owner": v} for i, v in enumerate(vals)]  # noqa: E731

    assert fit({"owner": "None"}, rows("None", None, "None"))  # null reads as "None"
    assert fit({"owner": "None"}, rows(None, "None"))  # first non-null is the constant
    assert fit({"owner": 1}, rows(1, "1"))  # same string form
    assert fit({"owner": "a"}, [*rows("a", "a"), "not a row", 3])  # non-object entries skipped
    assert not fit({"owner": None}, rows(None, None))  # Rust never reports an all-null constant
    assert not fit({"owner": "x"}, rows("x", None))  # null is "None", not "x"
    assert not fit({"owner": "x"}, rows("x", "y"))
    assert not fit({"owner": "y"}, rows("x", "x"))
    assert not fit({"owner": "x"}, [{"id": 0, "owner": "x"}, {"id": 1}])  # a missing key reads null
    assert not fit({"owner": "x"}, [1, "row"])  # no object row, nothing was factored


def test_lossless_compacted_table_survives_when_every_row_is_kept() -> None:
    """A lossless result keeps every row in `items` and its table in `compacted`.

    Matching every source row then does not mean nothing was compressed, so
    the audit-safe check must keep the compacted table instead of returning
    a passthrough."""
    from headroom.transforms.compaction_codec import expand_compacted, is_compacted
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    records = [
        {"id": i, "owner": f"user{i % 5}", "score": i / 3, "active": i % 2 == 0} for i in range(40)
    ]
    items_json = json.dumps(records)

    plain = SmartCrusher().crush_array_json(items_json)
    assert is_compacted(plain.get("compacted") or "")

    protected = SmartCrusher(
        SmartCrusherConfig(audit_safe=True, protected_patterns=["user0"])
    ).crush_array_json(items_json)

    compacted = protected.get("compacted") or ""
    assert is_compacted(compacted), protected.get("strategy_info")
    assert expand_compacted(compacted) == records
    assert protected.get("strategy_info") != "passthrough"


def test_crush_returns_the_input_when_protected_rows_are_too_deep_to_scan() -> None:
    """JSON nested past the recursion limit cannot be scanned for protected
    rows, so crush() keeps the input unchanged instead of raising or
    compressing it without protection."""
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    depth = 100_000
    content = "[" + '{"a":' * depth + '"keep"' + "}" * depth + "]"
    with pytest.raises(RecursionError):
        json.loads(content)

    result = SmartCrusher(SmartCrusherConfig(audit_safe=True, protected_patterns=["keep"])).crush(
        content
    )

    assert result.compressed == content
    assert result.original == content
    assert result.was_modified is False
