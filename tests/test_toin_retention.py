"""Regression tests for TOIN privacy and bounded retention."""

from __future__ import annotations

import errno
import json
import logging
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from headroom.proxy.tenant_key import _sanitize_tenant_key
from headroom.telemetry.backends import filesystem as fs_backend_module
from headroom.telemetry.backends.filesystem import (
    FileSystemTOINBackend,
    _volume_is_case_insensitive,
)
from headroom.telemetry.models import ToolSignature
from headroom.telemetry.toin import TOINConfig, ToolIntelligenceNetwork


def test_failed_auto_saves_respect_interval_and_retry_pending_data(tmp_path, caplog, monkeypatch):
    import headroom.telemetry.toin as toin_module

    clock = [10000.0]
    monkeypatch.setattr(toin_module, "time", SimpleNamespace(time=lambda: clock[0]))
    parent = tmp_path / "state"
    parent.write_text("blocked", encoding="utf-8", newline="\n")
    path = parent / "toin.json"
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=60))
    clock[0] += 60
    with caplog.at_level(logging.WARNING):
        for _ in range(4):
            toin.record_compression(
                tool_signature=_signature(456),
                original_count=10,
                compressed_count=5,
                original_tokens=100,
                compressed_tokens=50,
                strategy="test",
            )
    failures = [
        record for record in caplog.records if getattr(record, "event", None) == "toin_save_failed"
    ]
    assert len(failures) == 1
    assert toin._dirty is True

    parent.unlink()
    clock[0] += 60
    toin._maybe_auto_save()
    restored = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path)))
    assert restored.get_pattern(_signature(456).structure_hash).total_compressions == 4
    assert toin._dirty is False


def test_manual_save_can_retry_before_auto_save_interval(tmp_path):
    parent = tmp_path / "state"
    parent.write_text("blocked", encoding="utf-8", newline="\n")
    path = parent / "toin.json"
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=3600))
    toin.record_compression(
        tool_signature=_signature(789),
        original_count=10,
        compressed_count=5,
        original_tokens=100,
        compressed_tokens=50,
        strategy="test",
    )
    toin._last_save_time = 0
    toin._maybe_auto_save()
    assert toin._dirty is True
    parent.unlink()

    toin.save()

    assert _current_store_path(path).is_file()
    assert toin._dirty is False


def test_filesystem_save_reports_parent_directory_failure(tmp_path) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8", newline="\n")
    backend = FileSystemTOINBackend(str(blocked / "toin.json"))

    with pytest.raises(OSError):
        backend.save({"patterns": {}})


def test_failed_replace_preserves_store_and_cleans_temporary_file(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    path = tmp_path / "toin.json"
    backend = FileSystemTOINBackend(str(path))
    backend.save({"patterns": {"original": {}}})
    original = path.read_bytes()

    def fail_replace(self, target):
        raise OSError("replace unavailable")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replace unavailable"):
        backend.save({"patterns": {"new": {}}})

    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".toin_*.tmp"))


def test_filesystem_failure_keeps_toin_dirty_for_automatic_retry(tmp_path, caplog) -> None:
    parent = tmp_path / "state"
    path = parent / "toin.json"
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=3600))
    toin.record_compression(
        tool_signature=_signature(123),
        original_count=10,
        compressed_count=5,
        original_tokens=100,
        compressed_tokens=50,
        strategy="test",
    )
    toin._last_save_time = 0
    parent.write_text("temporarily blocked", encoding="utf-8", newline="\n")

    with caplog.at_level(logging.WARNING):
        toin.save()

    assert toin._dirty is True
    assert toin._last_save_time == 0
    assert any(getattr(record, "event", None) == "toin_save_failed" for record in caplog.records)

    parent.unlink()
    toin._maybe_auto_save()

    assert toin._dirty is False
    assert toin._last_save_time > 0
    restored = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path)))
    pattern = restored.get_pattern(_signature(123).structure_hash)
    assert pattern is not None
    assert pattern.total_compressions == 1


def _signature(index: int) -> ToolSignature:
    return ToolSignature.from_items([{f"field_{index}": "x"}])


def test_free_form_queries_are_not_persisted() -> None:
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=""))

    assert toin._anonymize_query_pattern("show me the contents of /private/secret.txt") is None
    assert toin._anonymize_query_pattern("status:error AND user:john") == (
        f"{toin._hash_field_name('status')}:* {toin._hash_field_name('user')}:*"
    )

    toin.record_retrieval(
        "signature",
        retrieval_type="search",
        query="show me the contents of /private/secret.txt",
    )
    pattern = toin.get_pattern("signature")
    assert pattern is not None
    assert pattern.query_pattern_frequency == {}


def test_query_pattern_length_is_bounded() -> None:
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=""))

    assert toin._anonymize_query_pattern("field:" + "x" * 1000) == (
        f"{toin._hash_field_name('field')}:*"
    )
    assert toin._anonymize_query_pattern(" ".join(f"field{i}:x" for i in range(200))) is None


def test_pattern_table_evicts_old_low_sample_patterns() -> None:
    config = TOINConfig(storage_path="", max_patterns=2)
    toin = ToolIntelligenceNetwork(config)

    for index in range(3):
        toin.record_compression(
            tool_signature=_signature(index),
            original_count=10,
            compressed_count=5,
            original_tokens=100,
            compressed_tokens=50,
            strategy="test",
        )

    assert len(toin._patterns) == 2
    assert _signature(0).structure_hash not in {
        pattern.tool_signature_hash for pattern in toin._patterns.values()
    }


def test_legacy_raw_query_keys_are_removed_on_load(tmp_path) -> None:
    path = tmp_path / "toin.json"
    payload = {
        "version": "2.0",
        "patterns": {
            "unknown|unknown|abc": {
                "tool_signature_hash": "abc",
                "query_pattern_frequency": {
                    "raw prompt containing secret source code": 4,
                    "status:* user:*": 3,
                    "1a2b3c4d:* 5e6f7a8b:*": 2,
                },
                "common_query_patterns": [
                    "raw prompt containing secret source code",
                    "status:* user:*",
                    "1a2b3c4d:* 5e6f7a8b:*",
                ],
            }
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path)))
    pattern = next(iter(toin._patterns.values()))

    assert pattern.query_pattern_frequency == {"1a2b3c4d:* 5e6f7a8b:*": 2}
    assert pattern.common_query_patterns == ["1a2b3c4d:* 5e6f7a8b:*"]
    # Rewritten at load, not on the next observation.
    on_disk = path.read_text(encoding="utf-8")
    assert "raw prompt containing secret source code" not in on_disk
    assert "status:* user:*" not in on_disk


def test_legacy_rewrite_failure_keeps_sanitized_import(tmp_path, monkeypatch, caplog) -> None:
    """Sanitized patterns import even when the rollback file cannot be rewritten.

    When the pre-upgrade file is read-only (or otherwise unwritable), the
    sanitized import must still land in memory and be persisted to the
    versioned sibling. A warning is surfaced so an operator can redact the
    rollback copy externally; the failure never strands the legacy history
    on the next load.
    """
    path = tmp_path / "toin.json"
    payload = {
        "version": "2.0",
        "patterns": {
            "unknown|unknown|abc": {
                "tool_signature_hash": "abc",
                "query_pattern_frequency": {
                    "raw prompt containing secret source code": 4,
                    "1a2b3c4d:* 5e6f7a8b:*": 2,
                },
                "common_query_patterns": [
                    "raw prompt containing secret source code",
                    "1a2b3c4d:* 5e6f7a8b:*",
                ],
            }
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8", newline="\n")

    original_save = FileSystemTOINBackend.save

    def fail_rollback_save(self, data):
        # Only the rollback file is unwritable; the v3 sibling must still save.
        if self._path == path:
            raise OSError("rollback mount is read-only")
        original_save(self, data)

    monkeypatch.setattr(FileSystemTOINBackend, "save", fail_rollback_save, raising=False)

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    pattern = next(iter(toin._patterns.values()))
    assert pattern.query_pattern_frequency == {"1a2b3c4d:* 5e6f7a8b:*": 2}

    # Sanitized import survived; rollback file still holds the raw text.
    [warning] = [
        r for r in caplog.records if getattr(r, "event", None) == "toin_rollback_rewrite_failed"
    ]
    assert "raw prompt containing secret source code" in path.read_text(encoding="utf-8")
    # The versioned sibling was written with the sanitized data.
    assert _current_store_path(path).is_file()
    assert "raw prompt containing secret source code" not in _current_store_path(path).read_text(
        encoding="utf-8"
    )


def test_legacy_rollback_lock_refusal_keeps_the_sanitized_import(tmp_path, caplog) -> None:
    """An unavailable rollback lock must not swallow the sanitized import.

    The rollback rewrite is refused before it touches the file, so the
    sanitizer's error path has to cover the refusal as well as an I/O error:
    otherwise the whole load aborts, nothing is imported, and the next save
    persists only what was learned after it.
    """
    path = tmp_path / "toin.json"
    payload = {
        "version": "2.0",
        "patterns": {
            "unknown|unknown|abc": {
                "tool_signature_hash": "abc",
                "query_pattern_frequency": {
                    "raw prompt containing secret source code": 4,
                    "1a2b3c4d:* 5e6f7a8b:*": 2,
                },
                "common_query_patterns": ["raw prompt containing secret source code"],
            }
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    before = path.read_bytes()
    (tmp_path / "toin.json.lock").mkdir()  # the rollback rewrite cannot take its lock

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))

    assert toin._patterns  # the sanitized history was imported, not dropped
    [refusal] = [
        r for r in caplog.records if getattr(r, "event", None) == "toin_rollback_rewrite_failed"
    ]
    assert "cannot take its publication lock" in refusal.error
    assert path.read_bytes() == before  # rollback file untouched

    _record(toin, 9)

    (tmp_path / "toin.json.lock").rmdir()
    toin.save()

    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    hashes = {pattern.tool_signature_hash for pattern in restarted._patterns.values()}
    assert hashes == {"abc", _signature(9).structure_hash}
    assert "raw prompt containing secret source code" not in _current_store_path(path).read_text(
        encoding="utf-8"
    )


def _record(toin: ToolIntelligenceNetwork, index: int) -> None:
    toin.record_compression(
        tool_signature=_signature(index),
        original_count=10,
        compressed_count=5,
        original_tokens=100,
        compressed_tokens=50,
        strategy="test",
    )


def _current_store_path(base: Path) -> Path:
    """Where this version writes: the version-suffixed sibling of ``base``."""
    return base.with_name(f"{base.stem}.v3{base.suffix}")


def _saved_store(path: Path, count: int) -> dict:
    """Write a store fixture at ``path`` and return its parsed content."""
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path="", auto_save_interval=0))
    for index in range(count):
        _record(toin, index)
    data = toin.export_patterns()
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    return data


def _skip_warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if getattr(r, "event", None) == "toin_import_skipped"]


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda entry: {k: v for k, v in entry.items() if k != "tool_signature_hash"},
        lambda entry: {**entry, "field_semantics": {"field_1": "not a dict"}},
        lambda entry: {**entry, "query_pattern_frequency": "not a dict"},
        lambda entry: {**entry, "query_pattern_frequency": {"1a2b3c4d:*": "many"}},
        lambda entry: {**entry, "seen_instance_hashes": "bad"},
        lambda entry: {**entry, "commonly_retrieved_fields": "abc"},
        lambda entry: {**entry, "sample_size": "x"},
        lambda entry: "not a pattern",
    ],
    ids=[
        "missing_signature_hash",
        "bad_field_semantics",
        "bad_query_frequencies",
        "bad_query_count",
        "tracking_list_is_a_string",
        "list_field_is_a_string",
        "count_is_a_string",
        "not_a_dict",
    ],
)
def test_malformed_pattern_does_not_drop_the_rest_of_the_store(tmp_path, caplog, corrupt) -> None:
    path = tmp_path / "toin.json"
    data = _saved_store(path, 5)
    keys = list(data["patterns"])
    data["patterns"][keys[1]] = corrupt(data["patterns"][keys[1]])
    path.write_text(json.dumps(data), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))

    assert len(toin._patterns) == 4
    [warning] = _skip_warnings(caplog)
    assert warning.skipped == 1
    assert warning.imported == 4

    # The next save used to write only the patterns read before the bad one.
    _record(toin, 99)
    toin.save()
    saved = json.loads(_current_store_path(path).read_text(encoding="utf-8"))["patterns"]
    assert set(keys) - {keys[1]} <= set(saved)
    assert len(saved) == 5


def test_foreign_store_keeps_the_healthy_entries_after_a_malformed_one(tmp_path, caplog) -> None:
    path = tmp_path / "toin.json"
    data = _saved_store(path, 3)
    keys = list(data["patterns"])
    # A string tracking list used to pass from_dict and then fail on .append()
    # while tracking the foreign source, outside the per-entry guard.
    data["patterns"][keys[0]]["seen_instance_hashes"] = "bad"
    data["instance_id"] = "foreign-instance"
    path.write_text(json.dumps(data), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))

    assert len(toin._patterns) == 2
    [warning] = _skip_warnings(caplog)
    assert warning.skipped == 1
    assert all("foreign-instance" in p._seen_instance_hashes for p in toin._patterns.values())

    toin.save()
    saved = json.loads(_current_store_path(path).read_text(encoding="utf-8"))["patterns"]
    assert set(saved) == set(keys[1:])


def test_failed_merge_leaves_the_existing_pattern_unchanged(caplog) -> None:
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=""))
    for index in range(2):
        _record(toin, index)
    exported = toin.export_patterns()
    keys = list(exported["patterns"])
    # to_dict() shares the pattern's containers, so snapshot through JSON.
    before = {key: json.loads(json.dumps(p.to_dict())) for key, p in toin._patterns.items()}

    bad = dict(exported["patterns"][keys[0]])
    # Passes from_dict, then fails part-way through _merge_patterns: the counts
    # and the "field_new" key are already added when the "x" value raises.
    bad["field_retrieval_frequency"] = {"field_new": 1, "field_0": "x"}
    healthy = dict(exported["patterns"][keys[1]])
    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin.import_patterns(
            {"instance_id": "foreign-instance", "patterns": {keys[0]: bad, keys[1]: healthy}}
        )

    [warning] = _skip_warnings(caplog)
    assert warning.skipped == 1
    first, second = (toin._patterns[key] for key in before)
    assert json.loads(json.dumps(first.to_dict())) == before[next(iter(before))]
    assert second.total_compressions == 2


def test_float_counts_written_by_merges_still_load(tmp_path, caplog) -> None:
    # _merge_patterns stores optimal_max_items as a weighted float.
    path = tmp_path / "toin.json"
    data = _saved_store(path, 2)
    for entry in data["patterns"].values():
        entry["optimal_max_items"] = 37.5
    path.write_text(json.dumps(data), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))

    assert len(toin._patterns) == 2
    assert _skip_warnings(caplog) == []


def test_valid_store_loads_without_a_skip_warning(tmp_path, caplog) -> None:
    path = tmp_path / "toin.json"
    _saved_store(path, 5)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))

    assert len(toin._patterns) == 5
    assert _skip_warnings(caplog) == []


def test_pre_upgrade_pool_that_collides_with_a_digested_key_is_dropped(tmp_path, caplog) -> None:
    """A v2 pool a legal id owned must not be handed to the tenant whose digest hits it.

    Before the digested form existed, ``tnt-acmecorp-80a1d5cc623b165f`` was a
    legitimate tenant id and owned that pool literally. ``acme.corp`` now
    digests to exactly that key, so importing the old pool would merge one
    tenant's learned patterns into another's.
    """
    path = tmp_path / "toin.json"
    data = _saved_store(path, 1)
    legacy_tenant = "tnt-acmecorp-80a1d5cc623b165f"
    [entry] = data["patterns"].values()
    [key] = data["patterns"]
    _, auth_mode, model_family, sig_hash = key.split("|")
    data["version"] = "2.0"
    data["patterns"] = {f"{legacy_tenant}|{auth_mode}|{model_family}|{sig_hash}": entry}
    path.write_text(json.dumps(data), encoding="utf-8")

    with caplog.at_level(logging.INFO, logger="headroom.telemetry.toin"):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))

    assert toin._patterns == {}
    [purge] = [
        r for r in caplog.records if getattr(r, "event", None) == "toin_tenant_key_upgrade_purge"
    ]
    assert purge.purged == 1

    # Only the purged pool is gone when the next save rewrites the file.
    toin.save()
    current = json.loads(_current_store_path(path).read_text(encoding="utf-8"))
    assert current["version"] == "3.0"
    assert current["patterns"] == {}
    # The pre-upgrade file is left as the rollback view.
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == "2.0"


def test_a_conforming_pool_survives_the_upgrade(tmp_path) -> None:
    """The purge is scoped to the digested sub-space, not to v2 stores."""
    path = tmp_path / "toin.json"
    data = _saved_store(path, 3)
    keys = list(data["patterns"])
    assert all(key.startswith("global|") for key in keys)
    data["version"] = "2.0"
    path.write_text(json.dumps(data), encoding="utf-8")

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))

    assert len(toin._patterns) == 3


def test_rollback_reader_cannot_resolve_v3_tenant_keys(tmp_path) -> None:
    """A rolled-back release must not read v3 pools under its old resolver.

    ``acme.corp`` records a pattern under the derived key
    ``tnt-acmecorp-80a1d5cc623b165f``. The previous release maps a tenant that
    literally sends that key onto the same pool, so it must never open the v3
    store: v3 writes to the version-suffixed sibling and the unversioned path,
    which the old release reads, stays at the pre-upgrade layout.
    """
    base = tmp_path / "toin.json"
    derived_tenant = _sanitize_tenant_key("acme.corp")
    assert derived_tenant == "tnt-acmecorp-80a1d5cc623b165f"
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(base), auto_save_interval=0))
    toin.record_compression(
        tool_signature=_signature(0),
        original_count=10,
        compressed_count=5,
        original_tokens=100,
        compressed_tokens=50,
        strategy="test",
        tenant_key=derived_tenant,
    )
    toin.save()

    v3 = json.loads(_current_store_path(base).read_text(encoding="utf-8"))
    [stored_key] = v3["patterns"]
    assert stored_key.split("|")[0] == derived_tenant

    # What the previous release opens: the configured path, its own resolver.
    previous_release_store = FileSystemTOINBackend(str(base)).load()
    assert previous_release_store == {}


def test_a_foreign_v3_store_keeps_its_digested_pools(caplog) -> None:
    """A store already written at v3 wrote those keys deliberately."""
    digest_key = "tnt-acmecorp-80a1d5cc623b165f"
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path="", auto_save_interval=0))
    _record(toin, 0)
    data = json.loads(json.dumps(toin.export_patterns()))
    [entry] = data["patterns"].values()
    [key] = data["patterns"]
    _, auth_mode, model_family, sig_hash = key.split("|")
    data["patterns"] = {f"{digest_key}|{auth_mode}|{model_family}|{sig_hash}": entry}
    assert data["version"] == "3.0"

    with caplog.at_level(logging.INFO, logger="headroom.telemetry.toin"):
        fresh = ToolIntelligenceNetwork(TOINConfig(storage_path="", auto_save_interval=0))
        fresh.import_patterns(data)

    assert len(fresh._patterns) == 1
    assert [
        r for r in caplog.records if getattr(r, "event", None) == "toin_tenant_key_upgrade_purge"
    ] == []


def test_versioned_store_writes_a_sibling_over_the_pre_upgrade_file(tmp_path) -> None:
    """v3 lives in its own file so a rolled-back reader cannot open it."""
    base = tmp_path / "toin.json"
    pre_upgrade = {"version": "2.0", "patterns": {"a": {"value": 1}}}
    base.write_text(json.dumps(pre_upgrade), encoding="utf-8")

    backend = FileSystemTOINBackend(str(base), store_version="3.0")
    assert backend.load() == pre_upgrade
    assert backend.loaded_pre_upgrade is True

    backend.save({"version": "3.0", "patterns": {}})

    current = _current_store_path(base)
    assert json.loads(current.read_text(encoding="utf-8"))["version"] == "3.0"
    assert json.loads(base.read_text(encoding="utf-8")) == pre_upgrade

    # Once this layout's file exists it wins: the pre-upgrade file is only
    # the one-time upgrade source and the rollback view.
    reloaded = FileSystemTOINBackend(str(base), store_version="3.0")
    assert reloaded.load()["version"] == "3.0"
    assert reloaded.loaded_pre_upgrade is False


def test_configured_v3_path_stays_independent_of_legacy_store(tmp_path) -> None:
    """``storage_path='toin.v3.json'`` must not import another store's data.

    Opening ``toin.v3.json`` reads/writes it in place with no pre-upgrade
    fallback, so saving under a different configured path (which lands in
    its own ``<name>.v3.json``) cannot leak into the ``toin.v3.json`` store.
    """
    legacy = tmp_path / "toin_legacy.json"
    v3 = tmp_path / "toin.v3.json"

    saved = ToolIntelligenceNetwork(TOINConfig(storage_path=str(legacy), auto_save_interval=0))
    saved.record_compression(
        tool_signature=_signature(0),
        original_count=10,
        compressed_count=5,
        original_tokens=100,
        compressed_tokens=50,
        strategy="test",
        tenant_key="acme.corp",
    )
    saved.save()
    assert saved._patterns

    opened = ToolIntelligenceNetwork(TOINConfig(storage_path=str(v3), auto_save_interval=0))
    assert opened._backend._path == v3
    assert opened._backend._pre_upgrade_path is None
    assert opened._backend.loaded_pre_upgrade is False
    assert opened._patterns == {}
    assert not v3.exists()


def test_explicit_backend_writes_v3_sibling_keeps_legacy_rollback(tmp_path) -> None:
    """An explicit backend given ``toin.json`` writes ``toin.v3.json`` in place of legacy.

    The unversioned file stays untouched as the rollback view; a previous
    release opening the legacy path reads its own layout, not v3 data.
    """
    base = tmp_path / "toin.json"
    base.write_text(json.dumps({"version": "2.0", "patterns": {}}), encoding="utf-8")
    v3 = tmp_path / "toin.v3.json"

    backend = FileSystemTOINBackend(str(base), store_version="3.0")
    assert backend._path == v3
    assert backend._pre_upgrade_path == base

    toin = ToolIntelligenceNetwork(
        TOINConfig(storage_path="", auto_save_interval=0), backend=backend
    )
    toin.record_compression(
        tool_signature=_signature(1),
        original_count=10,
        compressed_count=5,
        original_tokens=100,
        compressed_tokens=50,
        strategy="test",
        tenant_key="acme.corp",
    )
    toin.save()

    assert v3.is_file()
    assert json.loads(base.read_text(encoding="utf-8"))["version"] == "2.0"
    # Legacy reader opens its own layout, not the v3 store.
    assert FileSystemTOINBackend(str(base)).load()["version"] == "2.0"


def test_explicit_backend_without_store_version_writes_unversioned(tmp_path) -> None:
    """An explicit backend on ``toin.v3.json`` with no store_version writes in place.

    It must not double the suffix (``toin.v3.v3.json``) nor treat ``toin.json``
    as a pre-upgrade source: the names ``toin.json`` and ``toin.v3.json`` are
    independent stores.
    """
    v3 = tmp_path / "toin.v3.json"
    backend = FileSystemTOINBackend(str(v3))
    assert backend._path == v3
    assert backend._pre_upgrade_path is None

    toin = ToolIntelligenceNetwork(
        TOINConfig(storage_path="", auto_save_interval=0), backend=backend
    )
    toin.record_compression(
        tool_signature=_signature(2),
        original_count=10,
        compressed_count=5,
        original_tokens=100,
        compressed_tokens=50,
        strategy="test",
        tenant_key="acme.corp",
    )
    toin.save()

    assert v3.is_file()
    assert not (tmp_path / "toin.v3.v3.json").exists()
    assert not (tmp_path / "toin.json").exists()


def test_configured_path_cannot_clobber_another_instance_stores(tmp_path, caplog) -> None:
    """Two proxies deriving to the same write target do not overwrite each other.

    Proxy B is configured at ``toin.v3.json`` and writes it in place; proxy A
    is configured at ``toin.json`` and derives the same file. A must refuse
    rather than replace B's history, and B's store must survive untouched.
    """
    v3 = tmp_path / "toin.v3.json"
    legacy = tmp_path / "toin.json"

    backend_b = FileSystemTOINBackend(str(v3))
    toin_b = ToolIntelligenceNetwork(
        TOINConfig(storage_path="", auto_save_interval=0), backend=backend_b
    )
    for index in range(3):
        _record(toin_b, index)
    toin_b.save()
    b_before = v3.read_text(encoding="utf-8")

    # A must not import B's versioned store, even when legacy data exists.
    legacy.write_text(json.dumps(_saved_store(legacy, 2)), encoding="utf-8", newline="\n")

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin_a = ToolIntelligenceNetwork(TOINConfig(storage_path=str(legacy), auto_save_interval=0))
    # Foreign history must never be imported; A keeps its own legacy store.
    assert {pattern.tool_signature_hash for pattern in toin_a._patterns.values()} == {
        _signature(index).structure_hash for index in range(2)
    }
    toin_a.save()

    assert v3.read_text(encoding="utf-8") == b_before
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "owned by a differently configured path" in failure.error


def _legacy_v2_store(path: Path, indices: range) -> set[str]:
    """Write an ownerless v2 store holding ``indices``; return its signature hashes."""
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path="", auto_save_interval=0))
    for index in indices:
        _record(toin, index)
    data = toin.export_patterns()
    data["version"] = "2.0"
    data.pop("owner", None)
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    return {_signature(index).structure_hash for index in indices}


def test_ownerless_legacy_neighbor_at_the_migration_destination_is_preserved(
    tmp_path, caplog
) -> None:
    """An occupied destination without this path's owner stamp is not ours.

    Two independently configured proxies keep ownerless v2 stores at
    ``toin.json`` and ``toin.v3.json``. Upgrading the first derives
    ``toin.v3.json`` as its write target, which the second already occupies.
    Missing ownership is not evidence of a migration: the first proxy loads
    its own legacy store, and the neighbor's file stays byte-identical.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    first_hashes = _legacy_v2_store(first, range(0, 2))
    second_hashes = _legacy_v2_store(second, range(5, 7))
    first_before = first.read_bytes()
    second_before = second.read_bytes()

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
        loaded = {pattern.tool_signature_hash for pattern in toin._patterns.values()}
        assert loaded == first_hashes
        assert not loaded & second_hashes
        _record(toin, 9)
        toin.save()

    assert second.read_bytes() == second_before
    assert first.read_bytes() == first_before
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "owned by a differently configured path" in failure.error


def test_ownerless_legacy_neighbor_at_a_redirected_destination_is_preserved(tmp_path) -> None:
    """The legacy redirect from a version-named path checks the sibling's owner too.

    ``toin.v3.json`` holds a v2 store, so writes move to ``toin.v3.json.v3``.
    An ownerless store already there belongs to a proxy configured at that
    name: it is neither imported nor replaced.
    """
    configured = tmp_path / "toin.v3.json"
    sibling = tmp_path / "toin.v3.json.v3"
    own_hashes = _legacy_v2_store(configured, range(0, 2))
    neighbor_hashes = _legacy_v2_store(sibling, range(5, 7))
    sibling_before = sibling.read_bytes()

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(configured), auto_save_interval=0))
    loaded = {pattern.tool_signature_hash for pattern in toin._patterns.values()}
    assert loaded == own_hashes
    assert not loaded & neighbor_hashes
    _record(toin, 9)
    toin.save()

    assert sibling.read_bytes() == sibling_before


def test_saves_continue_after_the_conflicting_destination_is_archived(tmp_path) -> None:
    """Once this proxy writes the freed destination, later saves keep landing there.

    A neighbor's store blocks the derived write target at startup. After the
    operator archives it, the first save creates this proxy's own stamped
    store; every later save must keep updating it rather than refuse it as
    the neighbor's, or learning after the first save is lost on restart.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    _legacy_v2_store(first, range(0, 2))
    _legacy_v2_store(second, range(5, 7))

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    second.rename(tmp_path / "toin.v3.json.archived")
    _record(toin, 8)
    toin.save()
    _record(toin, 9)
    toin.save()
    assert not toin._dirty

    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    saved = {pattern.tool_signature_hash for pattern in restarted._patterns.values()}
    assert {_signature(8).structure_hash, _signature(9).structure_hash} <= saved


def test_neighbor_store_claimed_after_load_is_not_replaced_at_save(tmp_path, caplog) -> None:
    """A destination free at load time can be claimed before the first save.

    The proxy configured at ``toin.json`` finds ``toin.v3.json`` absent and
    loads its own legacy store. An independent ownerless v2 store then appears
    at that derived destination. Saving must not replace it: only a store
    naming this layout version and this path's owner stamp is ours to write,
    whether it arrived before or after load.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    first_hashes = _legacy_v2_store(first, range(0, 2))
    first_before = first.read_bytes()

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
        loaded = {pattern.tool_signature_hash for pattern in toin._patterns.values()}
        assert loaded == first_hashes

        _legacy_v2_store(second, range(5, 7))
        second_before = second.read_bytes()
        _record(toin, 9)
        toin.save()

    assert second.read_bytes() == second_before
    assert first.read_bytes() == first_before
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "owned by a differently configured path" in failure.error


def test_neighbor_store_present_before_load_is_not_read_into_history(tmp_path) -> None:
    """A destination claimed between construction and load stays out of history.

    The write target is chosen when the backend is built, so the neighbor's
    store can land in that window. Load must still read this proxy's own
    pre-upgrade store, not import the neighbor's patterns.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    first_hashes = _legacy_v2_store(first, range(0, 2))

    backend = FileSystemTOINBackend(str(first), store_version="3.0")
    assert backend.path == second
    assert not second.exists()  # write target chosen while it was free
    _legacy_v2_store(second, range(5, 7))  # an independent neighbor lands there
    second_before = second.read_bytes()

    loaded = {entry["tool_signature_hash"] for entry in backend.load()["patterns"].values()}

    assert loaded == first_hashes
    assert second.read_bytes() == second_before


def test_destination_published_during_startup_is_not_overwritten(
    tmp_path, caplog, monkeypatch
) -> None:
    """A store published after the presence probe carries history never loaded.

    Startup finds the destination absent and reads the legacy store. Another
    instance publishes a stamped store there before this process saves. The
    save must be refused, not overwrite the migrated pattern: a later restart
    loads and reconciles it.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    _legacy_v2_store(first, range(0, 2))
    seeded = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    _record(seeded, 3)
    seeded.save()
    migrated = second.read_bytes()
    second.unlink()

    real_present = fs_backend_module._store_present
    published: list[bool] = []

    def present_then_publish(path: Path) -> bool:
        result = real_present(path)
        if path == second and not published:
            published.append(True)
            second.write_bytes(migrated)  # atomic publish by another instance
        return result

    monkeypatch.setattr(fs_backend_module, "_store_present", present_then_publish)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
        loaded = {pattern.tool_signature_hash for pattern in toin._patterns.values()}
        assert loaded == {_signature(0).structure_hash, _signature(1).structure_hash}
        _record(toin, 9)
        toin.save()

    assert second.read_bytes() == migrated
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "published after this process started" in failure.error

    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    reconciled = {pattern.tool_signature_hash for pattern in restarted._patterns.values()}
    assert _signature(3).structure_hash in reconciled  # the migrated pattern survived


def test_foreign_store_published_mid_save_blocks_the_write(tmp_path, caplog, monkeypatch) -> None:
    """A foreign store claimed between the ownership probes is still preserved.

    The first probe during save observes the destination absent; a store
    stamped for a different configured path is published before the second
    probe. That probe sees it, and the save must refuse rather than serialize
    over another proxy's history.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    _legacy_v2_store(first, range(0, 2))

    other = ToolIntelligenceNetwork(TOINConfig(storage_path=str(second), auto_save_interval=0))
    _record(other, 5)
    other.save()
    claimed = second.read_bytes()
    second.unlink()

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    assert not second.exists()

    real_present = fs_backend_module._store_present
    armed = {"save": False, "published": False}

    def present_then_claim(path: Path) -> bool:
        found = real_present(path)
        if armed["save"] and not armed["published"] and path == second:
            armed["published"] = True
            second.write_bytes(claimed)  # a different configured path's store
        return found

    monkeypatch.setattr(fs_backend_module, "_store_present", present_then_claim)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        _record(toin, 9)
        armed["save"] = True
        toin.save()

    assert second.read_bytes() == claimed
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "published after this process started" in failure.error


def test_publication_after_both_ownership_checks_is_refused(tmp_path, caplog, monkeypatch) -> None:
    """The first publish must not replace a store claimed mid-serialization.

    The ownership checks pass while the destination is absent. A second
    backend configured explicitly at ``toin.v3.json`` claims the path while the
    first is still serializing to its temporary file. Publishing by rename
    would erase those bytes, so the first save refuses and a restart
    reconciles both histories.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    _legacy_v2_store(first, range(0, 2))

    other = ToolIntelligenceNetwork(TOINConfig(storage_path=str(second), auto_save_interval=0))
    _record(other, 5)
    other.save()
    claimed = second.read_bytes()
    second.unlink()

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    assert not second.exists()

    real_mkstemp = fs_backend_module.tempfile.mkstemp
    published: list[bool] = []

    def mkstemp_then_claim(*args, **kwargs):
        created = real_mkstemp(*args, **kwargs)
        if not published:
            published.append(True)
            second.write_bytes(claimed)  # the second backend's own save
        return created

    monkeypatch.setattr(fs_backend_module.tempfile, "mkstemp", mkstemp_then_claim)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        _record(toin, 9)
        toin.save()

    assert second.read_bytes() == claimed
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "published after this process started" in failure.error

    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    reconciled = {pattern.tool_signature_hash for pattern in restarted._patterns.values()}
    # The claimed store belongs to another configured path, so this process
    # keeps reading its own legacy history and leaves that file untouched.
    assert _signature(5).structure_hash not in reconciled
    assert second.read_bytes() == claimed


def test_explicit_v3_backend_saves_after_reading_a_published_store(tmp_path, monkeypatch) -> None:
    """A store that appears between the probes is read, so it may be written.

    Both backends are configured at ``toin.v3.json``. One publishes after the
    other's first presence probe reported absence but before the store is read,
    so the reader loads the published snapshot. Having reconciled that history,
    its next save must not be refused as an unclaimed publication.
    """
    second = tmp_path / "toin.v3.json"
    other = ToolIntelligenceNetwork(TOINConfig(storage_path=str(second), auto_save_interval=0))
    _record(other, 5)
    other.save()
    snapshot = second.read_bytes()
    second.unlink()

    real_present = fs_backend_module._store_present
    published: list[bool] = []

    def present_then_publish(path: Path) -> bool:
        found = real_present(path)
        if path == second and not published:
            published.append(True)
            second.write_bytes(snapshot)  # the first startup probe saw it absent
        return found

    monkeypatch.setattr(fs_backend_module, "_store_present", present_then_publish)

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(second), auto_save_interval=0))
    loaded = {pattern.tool_signature_hash for pattern in toin._patterns.values()}
    assert _signature(5).structure_hash in loaded  # the published snapshot was read

    _record(toin, 9)
    toin.save()

    assert not toin._dirty
    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(second), auto_save_interval=0))
    saved = {pattern.tool_signature_hash for pattern in restarted._patterns.values()}
    assert {_signature(5).structure_hash, _signature(9).structure_hash} <= saved


def test_claim_after_the_final_absence_check_is_not_replaced(tmp_path, caplog, monkeypatch) -> None:
    """A claim landing immediately before publication still wins.

    Another writer publishes the same path after this backend's last absence
    check. Publication must fail instead of replacing that complete snapshot,
    and must never expose a half-written store of its own.
    """
    second = tmp_path / "toin.v3.json"

    explicit = ToolIntelligenceNetwork(TOINConfig(storage_path=str(second), auto_save_interval=0))
    other = ToolIntelligenceNetwork(TOINConfig(storage_path=str(second), auto_save_interval=0))
    assert not second.exists()

    published: list[bytes] = []
    armed = {"done": False}

    def claim_once() -> None:
        if armed["done"]:
            return
        armed["done"] = True
        # Another process finished publishing after the absence check; it does
        # not share this process's lock, so its snapshot appears mid-publication.
        _record(other, 5)
        second.write_bytes(
            json.dumps(
                {
                    "version": "3.0",
                    "owner": "another-path",
                    "patterns": {"unknown|unknown|aaaa": {"count": 1}},
                }
            ).encode()
        )
        published.append(second.read_bytes())

    real_link = fs_backend_module.os.link

    def link_then_claim(src, dst, *args, **kwargs):
        if Path(dst) == second:
            claim_once()
        return real_link(src, dst, *args, **kwargs)

    real_fdopen = fs_backend_module.os.fdopen

    def fdopen_then_claim(fd, *args, **kwargs):
        # A create-then-fill publication would expose an empty store here,
        # which the other backend reads as malformed and replaces.
        claim_once()
        return real_fdopen(fd, *args, **kwargs)

    monkeypatch.setattr(fs_backend_module.os, "link", link_then_claim)
    monkeypatch.setattr(fs_backend_module.os, "fdopen", fdopen_then_claim)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        _record(explicit, 7)
        explicit.save()

    assert published
    assert json.loads(published[0].decode("utf-8"))["patterns"]  # complete snapshot
    assert second.read_bytes() == published[0]
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "published after this process started" in failure.error


def test_legacy_store_read_after_a_denied_version_probe_keeps_the_rollback(
    tmp_path, monkeypatch
) -> None:
    """A legacy layout only detected on read is not rewritten in place.

    The constructor's version probe is denied, so the configured
    ``toin.v3.json`` is treated as current. Load then reads v2 from it: the
    file stays the rollback view and writes move to the versioned sibling.
    """
    configured = tmp_path / "toin.v3.json"
    own_hashes = _legacy_v2_store(configured, range(0, 2))
    configured_before = configured.read_bytes()

    real_open = open
    denied = {"count": 0}

    def deny_first_read(file, *args, **kwargs):
        if (
            isinstance(file, (str, os.PathLike))
            and Path(file) == configured
            and denied["count"] == 0
        ):
            denied["count"] += 1
            raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", deny_first_read)

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(configured), auto_save_interval=0))
    loaded = {pattern.tool_signature_hash for pattern in toin._patterns.values()}
    assert loaded == own_hashes  # read on load despite the denied probe

    _record(toin, 9)
    toin.save()

    assert configured.read_bytes() == configured_before  # v2 kept as rollback
    sibling = tmp_path / "toin.v3.json.v3"
    assert sibling.exists()  # writes moved to the versioned sibling
    written = json.loads(sibling.read_text(encoding="utf-8"))
    assert written["version"] == "3.0"
    assert _signature(9).structure_hash in json.dumps(written)


def test_case_variant_appearing_after_the_listing_is_not_folded(tmp_path, monkeypatch) -> None:
    """A second entry created after the listing must not read as case folding.

    Folding here would change this proxy's owner stamp, so its own store would
    look foreign on the next load. The lookup re-lists before believing the
    match and otherwise lets the exclusive write probe decide.
    """
    live = {"Toin.v3.json"}
    listings = {"count": 0}

    def fake_iterdir(self):
        assert self == tmp_path
        snapshot = sorted(live)
        listings["count"] += 1
        if listings["count"] == 1:
            live.add("toin.v3.json")  # the variant lands after this listing
        return iter([tmp_path / name for name in snapshot])

    def fake_lexists(path):
        name = Path(path).name
        if name.startswith(".headroom_case_probe_"):
            return False  # a case-sensitive volume: no folded probe spelling
        return name in live

    monkeypatch.setattr(Path, "iterdir", fake_iterdir)
    monkeypatch.setattr(fs_backend_module.os.path, "lexists", fake_lexists)
    fs_backend_module._case_insensitive_volumes.pop(str(tmp_path), None)

    assert fs_backend_module._volume_is_case_insensitive(tmp_path) is False


def test_publication_without_hard_links_is_refused(tmp_path, caplog, monkeypatch) -> None:
    """Without a no-replace atomic primitive the save is refused, not renamed.

    A create-then-fill fallback would expose an empty store that another
    backend reads as malformed and replaces, losing this snapshot.
    """
    first = tmp_path / "toin.json"
    _legacy_v2_store(first, range(0, 2))
    before = first.read_bytes()

    from_first = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))

    def no_hard_links(*args, **kwargs):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(fs_backend_module.os, "link", no_hard_links)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        _record(from_first, 5)
        from_first.save()

    assert first.read_bytes() == before  # the rollback view is untouched
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "cannot be published atomically" in failure.error


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_first_and_later_publications_keep_owner_only_permissions(tmp_path) -> None:
    """A fresh store is 0600 on creation, like every rewrite of it.

    An exclusive create under umask 002 would land at 0664 for the first save
    and 0600 for the next one, publishing the store more widely than mkstemp
    ever does.
    """
    store = tmp_path / "toin.v3.json"
    previous_umask = os.umask(0o002)
    try:
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(store), auto_save_interval=0))
        _record(toin, 5)
        toin.save()
        first_mode = stat.S_IMODE(store.stat().st_mode)
        _record(toin, 6)
        toin.save()
        second_mode = stat.S_IMODE(store.stat().st_mode)
    finally:
        os.umask(previous_umask)

    assert first_mode == 0o600
    assert second_mode == 0o600


def test_legacy_raw_query_text_is_redacted_in_the_rollback_file(tmp_path, monkeypatch) -> None:
    """A legacy store first read during load is pre-upgrade, so it is redacted.

    The constructor's version probe is denied, so the configured
    ``toin.v3.json`` looks current; the read still finds v2 and turns that file
    into the rollback view. Its raw query keys must be redacted there too, not
    only in the sibling that takes over the writes.
    """
    configured = tmp_path / "toin.v3.json"
    _legacy_v2_store(configured, range(0, 2))
    payload = json.loads(configured.read_text(encoding="utf-8"))
    key = next(iter(payload["patterns"]))
    payload["patterns"][key]["query_pattern_frequency"] = {
        "1a2b3c4d:1a2b3c4d 5e6f7a8b:5e6f7a8b": 2,
        "GET /status?token=SECRET-QUERY 0123456789abcdef:0123456789abcdef": 1,
    }
    configured.write_text(json.dumps(payload), encoding="utf-8")

    real_open = open
    denied = {"count": 0}

    def deny_first_open(file, *args, **kwargs):
        if (
            isinstance(file, (str, os.PathLike))
            and Path(file) == configured
            and denied["count"] == 0
        ):
            denied["count"] += 1
            raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", deny_first_open)

    ToolIntelligenceNetwork(TOINConfig(storage_path=str(configured), auto_save_interval=0))
    sibling = tmp_path / "toin.v3.json.v3"
    assert sibling.exists()  # writes moved to the versioned sibling

    assert "SECRET-QUERY" not in sibling.read_text(encoding="utf-8")
    assert "SECRET-QUERY" not in configured.read_text(encoding="utf-8")


def test_explicit_v3_first_publication_does_not_replace_a_store_claimed_mid_save(
    tmp_path, caplog, monkeypatch
) -> None:
    """The reverse order: the explicitly configured backend publishes second.

    ``toin.v3.json`` holds a truncated store, which both backends find
    writable (no readable history). The ``toin.json`` backend recovers first and
    publishes a valid snapshot while the explicit backend is serializing; the
    explicit save must refuse rather than overwrite that recovery.
    """
    legacy = tmp_path / "toin.json"
    explicit = tmp_path / "toin.v3.json"
    _legacy_v2_store(legacy, range(0, 2))
    explicit.write_bytes(b"{")

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(explicit), auto_save_interval=0))
    other = ToolIntelligenceNetwork(TOINConfig(storage_path=str(legacy), auto_save_interval=0))
    assert explicit.exists()

    real_mkstemp = fs_backend_module.tempfile.mkstemp
    published: list[bytes] = []

    def mkstemp_then_claim(*args, **kwargs):
        created = real_mkstemp(*args, **kwargs)
        if not published:
            published.append(b"")
            with monkeypatch.context() as inner:
                inner.setattr(fs_backend_module.tempfile, "mkstemp", real_mkstemp)
                _record(other, 5)
                other.save()  # the toin.json backend's first publication
            published[0] = explicit.read_bytes()
        return created

    monkeypatch.setattr(fs_backend_module.tempfile, "mkstemp", mkstemp_then_claim)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        _record(toin, 9)
        toin.save()

    assert published[0]
    assert explicit.read_bytes() == published[0]
    assert toin._dirty
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "published after this process started" in failure.error


def test_recovery_is_refused_when_the_publication_lock_is_unavailable(tmp_path, caplog) -> None:
    """A lock that cannot be opened refuses the write instead of racing.

    An obstructed ``.lock`` path would leave validation and replacement
    uncoordinated, so recovery fails closed: the work stays pending and lands
    once the obstruction is gone.
    """
    legacy = tmp_path / "toin.json"
    target = tmp_path / "toin.v3.json"
    _legacy_v2_store(legacy, range(0, 2))
    target.write_bytes(b"{")
    (tmp_path / "toin.v3.json.lock").mkdir()

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(target), auto_save_interval=0))
    _record(toin, 9)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin.save()

    assert toin._dirty  # the recovery is kept, not dropped
    assert target.read_bytes() == b"{"

    (tmp_path / "toin.v3.json.lock").rmdir()

    toin.save()

    assert toin._dirty is False
    published = json.loads(target.read_text(encoding="utf-8"))
    assert _signature(9).structure_hash in json.dumps(published)


@pytest.mark.parametrize("paused", ["explicit", "neighbor"])
def test_recovery_replacement_is_not_raced_by_the_other_writer(
    tmp_path, caplog, monkeypatch, paused
) -> None:
    """A writer paused just before its replacement still cannot be overwritten.

    Both backends recover a truncated store. One is paused after validating it
    and before replacing it; the other runs its own recovery in that window.
    Exactly one save may succeed, the surviving file must be that save's
    complete snapshot, and the other must stay dirty instead of erasing it.
    """
    legacy = tmp_path / "toin.json"
    target = tmp_path / "toin.v3.json"
    _legacy_v2_store(legacy, range(0, 2))
    target.write_bytes(b"{")

    networks = {
        "explicit": ToolIntelligenceNetwork(
            TOINConfig(storage_path=str(target), auto_save_interval=0)
        ),
        "neighbor": ToolIntelligenceNetwork(
            TOINConfig(storage_path=str(legacy), auto_save_interval=0)
        ),
    }
    winner = networks[paused]
    loser = networks["neighbor" if paused == "explicit" else "explicit"]
    monkeypatch.setattr(fs_backend_module, "_PUBLICATION_LOCK_TIMEOUT", 0.2)

    real_replace = Path.replace
    resumed: list[bytes] = []

    def replace_paused(self_path, destination, *args, **kwargs):
        if not resumed and Path(destination) == target:
            resumed.append(b"")
            with monkeypatch.context() as inner:
                inner.setattr(Path, "replace", real_replace)
                _record(loser, 5)
                loser.save()  # the other writer's recovery, mid-replacement
        return real_replace(self_path, destination, *args, **kwargs)

    monkeypatch.setattr(Path, "replace", replace_paused)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        _record(winner, 9)
        winner.save()

    published = json.loads(target.read_text(encoding="utf-8"))
    assert _signature(9).structure_hash in json.dumps(published)  # the paused writer won
    assert winner._dirty is False
    assert loser._dirty is True  # its snapshot was not erased, so it keeps work

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        loser.save()  # revalidated against the finished store

    assert json.loads(target.read_text(encoding="utf-8")) == published
    assert loser._dirty is True


def test_explicit_v3_backend_keeps_saving_after_its_first_publication(tmp_path) -> None:
    """Exclusive first publication applies once: later saves replace the own store."""
    explicit = tmp_path / "toin.v3.json"
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(explicit), auto_save_interval=0))
    _record(toin, 1)
    toin.save()
    _record(toin, 2)
    toin.save()
    assert not toin._dirty

    restarted = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(explicit), auto_save_interval=0)
    )
    saved = {pattern.tool_signature_hash for pattern in restarted._patterns.values()}
    assert {_signature(1).structure_hash, _signature(2).structure_hash} <= saved


def test_transient_read_error_at_startup_still_allows_the_next_save(tmp_path) -> None:
    """One failed ownership probe must not guard the store for the whole process.

    The destination fails to open once and succeeds afterwards. Startup then
    reads the migrated store, so its history is reconciled: the guard must not
    fire, and the patterns recorded afterwards must survive a restart.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    _legacy_v2_store(first, range(0, 2))
    seeded = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    _record(seeded, 3)
    seeded.save()

    real_open = open
    attempts = {"destination": 0}

    def flaky_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and Path(file) == second:
            attempts["destination"] += 1
            if attempts["destination"] == 1:
                raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    with patch("builtins.open", flaky_open):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
        loaded = {pattern.tool_signature_hash for pattern in toin._patterns.values()}
        assert _signature(3).structure_hash in loaded  # migrated history read
        _record(toin, 9)
        toin.save()

    assert not toin._dirty
    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    saved = {pattern.tool_signature_hash for pattern in restarted._patterns.values()}
    assert {_signature(3).structure_hash, _signature(9).structure_hash} <= saved


def test_unreadable_neighbor_destination_is_not_overwritten(tmp_path, caplog, monkeypatch) -> None:
    """A destination that cannot be read is not assumed free at save time.

    The neighbor's store opens with a permission error while the directory
    stays writable. Ownership cannot be verified, so the proxy keeps its own
    legacy history and refuses the write instead of replacing the file.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    first_hashes = _legacy_v2_store(first, range(0, 2))
    _legacy_v2_store(second, range(5, 7))
    second_before = second.read_bytes()
    real_open = open

    def guarded_open(file, *args, **kwargs):
        if Path(file) == second:
            raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guarded_open)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
        loaded = {pattern.tool_signature_hash for pattern in toin._patterns.values()}
        assert loaded == first_hashes
        _record(toin, 9)
        toin.save()

    assert second.read_bytes() == second_before
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "owned by a differently configured path" in failure.error


def test_destination_becoming_unreadable_after_load_is_not_replaced(
    tmp_path, caplog, monkeypatch
) -> None:
    """Ownership readable at load can fail at save; the target stays untouched.

    The store is this proxy's own when loaded. It then becomes unreadable (a
    neighboring account republished it with private permissions). Ownership
    cannot be verified any more, so the save is refused rather than renaming
    over history this process can no longer inspect.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    _legacy_v2_store(first, range(0, 2))
    seeded = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    _record(seeded, 3)
    seeded.save()
    second_before = second.read_bytes()

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    assert {_signature(3).structure_hash} <= {
        pattern.tool_signature_hash for pattern in toin._patterns.values()
    }
    real_open = open

    def guarded_open(file, *args, **kwargs):
        if Path(file) == second:
            raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guarded_open)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        _record(toin, 9)
        toin.save()

    assert second.read_bytes() == second_before
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "owned by a differently configured path" in failure.error


def test_read_denial_cleared_before_save_keeps_the_migrated_store(
    tmp_path, caplog, monkeypatch
) -> None:
    """Restored read access must not let a stale snapshot replace the store.

    Load could not open the migrated store and fell back to the configured
    legacy file. Access returns without a reload, so what memory holds is the
    legacy snapshot plus whatever was learned since, not the migrated history.
    The save must refuse until that store is loaded and reconciled.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    _legacy_v2_store(first, range(0, 2))
    seeded = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    _record(seeded, 3)
    seeded.save()
    second_before = second.read_bytes()

    real_open = open
    denial = {"active": True}

    def guarded_open(file, *args, **kwargs):
        if denial["active"] and Path(file) == second:
            raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guarded_open)

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    loaded = {pattern.tool_signature_hash for pattern in toin._patterns.values()}
    assert loaded == {_signature(0).structure_hash, _signature(1).structure_hash}
    assert _signature(3).structure_hash not in loaded  # the migrated store was unreadable

    denial["active"] = False  # access returns; nothing re-reads the migrated store
    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        _record(toin, 9)
        toin.save()

    assert second.read_bytes() == second_before
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "could not be read at load" in failure.error

    # A restart that can read the store reconciles both histories and writes again.
    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    reconciled = {pattern.tool_signature_hash for pattern in restarted._patterns.values()}
    assert _signature(3).structure_hash in reconciled
    _record(restarted, 4)
    restarted.save()
    final = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    assert {pattern.tool_signature_hash for pattern in final._patterns.values()} >= {
        _signature(3).structure_hash,
        _signature(4).structure_hash,
    }


def test_malformed_destination_does_not_strand_the_legacy_store(tmp_path) -> None:
    """Unreadable JSON at the write target must not hide the pre-upgrade store.

    The destination holds bytes no proxy can parse, so it carries no history:
    the load falls back to the configured legacy store, and the save that
    follows keeps those patterns instead of starting a fresh store that would
    orphan them.
    """
    first = tmp_path / "toin.json"
    second = tmp_path / "toin.v3.json"
    first_hashes = _legacy_v2_store(first, range(0, 2))
    second.write_text("{", encoding="utf-8", newline="\n")

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    loaded = {pattern.tool_signature_hash for pattern in toin._patterns.values()}
    assert loaded == first_hashes
    _record(toin, 9)
    toin.save()

    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(first), auto_save_interval=0))
    saved = {pattern.tool_signature_hash for pattern in restarted._patterns.values()}
    assert first_hashes <= saved
    assert _signature(9).structure_hash in saved


def test_an_untraversable_store_directory_does_not_break_initialization(
    tmp_path, monkeypatch
) -> None:
    """A store the process cannot stat degrades to an empty TOIN, not a crash.

    ``Path.exists`` raises ``PermissionError`` on Python 3.11 when a directory
    on the path cannot be searched. Startup must leave that to the guarded
    load instead of failing while choosing the write target.
    """
    base = tmp_path / "toin.json"
    blocked = _current_store_path(base)
    real_exists = Path.exists

    def exists(self: Path, *args, **kwargs) -> bool:
        if self == blocked:
            raise PermissionError(13, "Permission denied", str(self))
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", exists)
    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(base), auto_save_interval=0))
    assert toin._patterns == {}


def test_access_restored_after_startup_does_not_erase_unread_history(
    tmp_path, monkeypatch, caplog
) -> None:
    """A store startup could not read is never replaced by later learning.

    The directory denies traversal while TOIN starts, so the existing store
    is not loaded. Once access returns, a save would otherwise overwrite that
    history with only the patterns learned since startup.
    """
    base = tmp_path / "toin.json"
    store = _current_store_path(base)
    seeded = ToolIntelligenceNetwork(TOINConfig(storage_path=str(base), auto_save_interval=0))
    for index in range(3):
        _record(seeded, index)
    seeded.save()
    before = store.read_bytes()

    real_exists, real_stat = Path.exists, Path.stat

    def exists(self: Path, *args, **kwargs) -> bool:
        if self == store:
            raise PermissionError(13, "Permission denied", str(self))
        return real_exists(self, *args, **kwargs)

    def stat(self: Path, *args, **kwargs):
        if self == store:
            raise PermissionError(13, "Permission denied", str(self))
        return real_stat(self, *args, **kwargs)

    # Python 3.11: an untraversable directory makes both raise.
    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", exists)
        patch.setattr(Path, "stat", stat)
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(base), auto_save_interval=0))
    assert toin._patterns == {}

    _record(toin, 9)
    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin.save()

    assert store.read_bytes() == before
    assert toin._dirty
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "could not be read" in failure.error


def test_suppressed_permission_error_does_not_erase_unread_history(
    tmp_path, monkeypatch, caplog
) -> None:
    """Python 3.12+ ``Path.exists`` reports an untraversable store as absent.

    It swallows the ``PermissionError`` the 3.11 variant above raises, so the
    store must be detected by a status check that keeps permission errors:
    an inaccessible store is unread history, not a missing file.
    """
    base = tmp_path / "toin.v3.json"
    seeded = ToolIntelligenceNetwork(TOINConfig(storage_path=str(base), auto_save_interval=0))
    for index in range(3):
        _record(seeded, index)
    seeded.save()
    before = base.read_bytes()

    real_exists, real_stat = Path.exists, Path.stat

    def exists(self: Path, *args, **kwargs) -> bool:
        return False if self == base else real_exists(self, *args, **kwargs)

    def stat(self: Path, *args, **kwargs):
        if self == base:
            raise PermissionError(13, "Permission denied", str(self))
        return real_stat(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", exists)
        patch.setattr(Path, "stat", stat)
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(base), auto_save_interval=0))
    assert toin._patterns == {}

    _record(toin, 9)
    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin.save()

    assert base.read_bytes() == before
    assert toin._dirty
    [failure] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert "could not be read" in failure.error


@pytest.mark.parametrize(
    ("configured", "expected_write", "expected_pre_upgrade"),
    [
        ("toin.json", "toin.v3.json", "toin.json"),
        ("toin.v3.json", "toin.v3.json", None),
        ("toin.v3", "toin.v3", None),
        ("toin", "toin.v3", "toin"),
    ],
)
def test_version_paths_never_double_the_version_marker(
    tmp_path, configured, expected_write, expected_pre_upgrade
) -> None:
    """Only an unversioned path derives the versioned sibling.

    An extensionless ``toin.v3`` must be read as already versioned: without
    the extension-aware check, ``path.suffix`` is ``.v3`` and the derived
    sibling becomes ``toin.v3.v3``, leaving the configured file stale.
    """
    source = tmp_path / configured
    backend = FileSystemTOINBackend(str(source), store_version="3.0")

    assert backend._path == tmp_path / expected_write
    assert backend._pre_upgrade_path == (
        tmp_path / expected_pre_upgrade if expected_pre_upgrade else None
    )


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("name", ["toin.v3", "toin.v3.json"])
def test_version_like_legacy_path_preserves_rollback(tmp_path, explicit, name) -> None:
    path = tmp_path / name
    data = _saved_store(path, 2)
    data["version"] = "2.0"
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    before = path.read_bytes()
    backend = FileSystemTOINBackend(str(path)) if explicit else None
    toin = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(path), auto_save_interval=0), backend=backend
    )
    assert len(toin._patterns) == 2
    toin.save()
    assert path.read_bytes() == before
    assert toin._backend.path != path
    assert (
        len(
            ToolIntelligenceNetwork(
                TOINConfig(storage_path=str(path), auto_save_interval=0),
                backend=FileSystemTOINBackend(str(path)) if explicit else None,
            )._patterns
        )
        == 2
    )


def test_owner_accepts_equivalent_paths(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    first = ToolIntelligenceNetwork(TOINConfig(storage_path="toin.json", auto_save_interval=0))
    _record(first, 1)
    first.save()
    second = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(tmp_path / "toin.json"), auto_save_interval=0)
    )
    assert len(second._patterns) == 1
    _record(second, 2)
    second.save()
    assert len(json.loads(second._backend.path.read_text(encoding="utf-8"))["patterns"]) == 2


def test_archiving_the_rollback_copy_keeps_the_migrated_store(tmp_path) -> None:
    """The write-target decision must survive the rollback copy being archived.

    A configured name that already looks versioned (``toin.v3.json``) holding
    legacy data migrates to a ``.v3`` sibling. If the decision depended on the
    configured file still existing, archiving that rollback copy would make
    the next start open a fresh store at the configured name and orphan the
    learned history in the sibling.
    """
    path = tmp_path / "toin.v3.json"
    data = _saved_store(path, 2)
    data["version"] = "2.0"
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")

    first = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert len(first._patterns) == 2
    first.save()
    migrated = first._backend.path
    assert migrated != path

    # Operator archives the rollback copy.
    archived = tmp_path / "archive" / path.name
    archived.parent.mkdir()
    path.rename(archived)

    second = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert second._backend.path == migrated
    assert len(second._patterns) == 2
    _record(second, 99)
    second.save()
    assert len(json.loads(migrated.read_text(encoding="utf-8"))["patterns"]) == 3
    # The configured name stays the rollback view: not rewritten, not recreated.
    assert not path.exists()


def _deny_sibling_opens(monkeypatch, migrated: Path, remaining: int) -> None:
    """Make the first ``remaining`` opens of ``migrated`` fail with EACCES."""
    real_open = open
    state = {"left": remaining}

    def guarded_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and Path(file) == migrated and state["left"] > 0:
            state["left"] -= 1
            raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", guarded_open)
    return real_open  # the undo value: ``open`` here already resolves to the guard


def test_archive_restart_retries_a_transient_denial_on_the_migrated_store(
    tmp_path, monkeypatch
) -> None:
    """A denial that clears on retry still finds the migrated history.

    The archived rollback copy leaves the versioned sibling as the only store.
    Refusing to read it once must not be mistaken for its absence: that would
    write a fresh store at the configured name and orphan what was learned.
    """
    path = tmp_path / "toin.v3.json"
    data = _saved_store(path, 2)
    data["version"] = "2.0"
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")

    first = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    first.save()
    migrated = first._backend.path
    assert migrated != path
    path.rename(tmp_path / f"{path.name}.archived")

    _deny_sibling_opens(monkeypatch, migrated, 1)

    second = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert second._backend.path == migrated
    assert len(second._patterns) == 2

    _record(second, 99)
    second.save()

    assert second._dirty is False
    assert len(json.loads(migrated.read_text(encoding="utf-8"))["patterns"]) == 3
    assert not path.exists()  # no fresh store at the configured name


def test_archive_restart_with_a_persistent_denial_keeps_the_writes_pending(
    tmp_path, monkeypatch, caplog
) -> None:
    """Persistent denial leaves the writes pending, not rerouted to a new store.

    The sibling still holds the migrated history, so an unreadable sibling is
    not an absent one: save() stays guarded and the configured name is never
    recreated with the history it could not read.
    """
    path = tmp_path / "toin.v3.json"
    data = _saved_store(path, 2)
    data["version"] = "2.0"
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")

    first = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    first.save()
    migrated = first._backend.path
    path.rename(tmp_path / f"{path.name}.archived")

    _deny_sibling_opens(monkeypatch, migrated, 10)

    second = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert second._backend.path == migrated
    _record(second, 99)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        second.save()

    [refusal] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    # An unreadable sibling counts as another instance's history: either guard
    # (destination unread at load, or claimed by an unreadable store) refuses.
    assert "refusing to overwrite" in refusal.error or "could not be read at load" in refusal.error
    assert second._dirty is True
    assert not path.exists()


def test_archive_restart_returns_writes_to_the_configured_store_when_the_sibling_is_foreign(
    tmp_path, monkeypatch
) -> None:
    """A sibling that is not ours must not keep the writes after a denial.

    Startup cannot read the sibling and routes writes there to keep a migrated
    history safe. When access returns and the sibling turns out to belong to
    another configured path, the healthy configured store must keep saving and
    the neighbour must stay untouched, instead of every save being refused.
    """
    path = tmp_path / "toin.v3.json"
    path.write_text(json.dumps(_saved_store(path, 2)), encoding="utf-8", newline="\n")

    sibling = tmp_path / "toin.v3.json.v3"
    neighbour = ToolIntelligenceNetwork(TOINConfig(storage_path=str(sibling), auto_save_interval=0))
    _record(neighbour, 7)
    neighbour.save()
    neighbour_bytes = sibling.read_bytes()

    restore_open = _deny_sibling_opens(monkeypatch, sibling, 10)

    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert restarted._backend.path == sibling  # guarded while unreadable

    monkeypatch.setattr("builtins.open", restore_open)  # access returns
    _record(restarted, 99)
    restarted.save()

    assert restarted._dirty is False
    assert sibling.read_bytes() == neighbour_bytes  # the neighbour is untouched
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert _signature(99).structure_hash in json.dumps(saved)
    assert len(saved["patterns"]) == 3

    again = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert len(again._patterns) == 3


def test_fallback_read_does_not_import_another_paths_store(tmp_path, monkeypatch, caplog) -> None:
    """An unreadable sibling must not make a neighbour's store look like ours.

    The fallback read exists for a pre-upgrade file this path migrated. One
    that names another configured path is that path's history, so with the
    sibling blocked nothing is imported rather than attributed here.
    """
    owner_path = tmp_path / "toin.json"
    configured = tmp_path / "toin.v3.json"
    other = ToolIntelligenceNetwork(TOINConfig(storage_path=str(owner_path), auto_save_interval=0))
    _record(other, 7)
    other.save()
    assert configured.exists()  # toin.json migrates to toin.v3.json
    owned_bytes = configured.read_bytes()

    sibling = tmp_path / "toin.v3.json.v3"
    neighbour = ToolIntelligenceNetwork(TOINConfig(storage_path=str(sibling), auto_save_interval=0))
    _record(neighbour, 11)
    neighbour.save()

    _deny_sibling_opens(monkeypatch, sibling, 10)
    _deny_sibling_opens(monkeypatch, configured, 1)  # the ownership probe is denied

    explicit = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(configured), auto_save_interval=0)
    )

    assert explicit._patterns == {}  # nothing imported from the neighbour store
    assert explicit._backend.path == sibling
    _record(explicit, 99)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        explicit.save()

    assert explicit._dirty is True  # writes stay pending while blocked
    assert configured.read_bytes() == owned_bytes


def test_blocked_migration_keeps_the_legacy_rollback_file(tmp_path, monkeypatch) -> None:
    """A pre-upgrade configured store is not rewritten by a returned writer.

    With the sibling unreadable the writes were routed there, so the
    configured file is still the rollback view. Once access returns and the
    sibling turns out foreign, the writer must not fall back to rewriting that
    pre-upgrade file in the new layout: both files stay as they are.
    """
    path = tmp_path / "toin.v3.json"
    legacy_hashes = _legacy_v2_store(path, range(2))
    legacy_bytes = path.read_bytes()

    sibling = tmp_path / "toin.v3.json.v3"
    neighbour = ToolIntelligenceNetwork(TOINConfig(storage_path=str(sibling), auto_save_interval=0))
    _record(neighbour, 11)
    neighbour.save()
    neighbour_bytes = sibling.read_bytes()

    restore_open = _deny_sibling_opens(monkeypatch, sibling, 10)

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert toin._backend.path == sibling
    assert {pattern.tool_signature_hash for pattern in toin._patterns.values()} == legacy_hashes

    monkeypatch.setattr("builtins.open", restore_open)
    _record(toin, 99)

    toin.save()

    assert toin._dirty is True
    assert path.read_bytes() == legacy_bytes  # rollback view untouched
    assert sibling.read_bytes() == neighbour_bytes


def test_save_waits_when_the_configured_history_could_not_be_loaded(
    tmp_path, monkeypatch, caplog
) -> None:
    """Denying both files must not let a save replace the unread history.

    The sibling is blocked, so the configured store is the fallback read; when
    that read is denied too, this path's history is unknown. The write guard
    must hold until a load actually reads it, whatever the sibling turns out
    to be.
    """
    path = tmp_path / "toin.v3.json"
    path.write_text(json.dumps(_saved_store(path, 2)), encoding="utf-8", newline="\n")
    configured_bytes = path.read_bytes()

    sibling = tmp_path / "toin.v3.json.v3"
    neighbour = ToolIntelligenceNetwork(TOINConfig(storage_path=str(sibling), auto_save_interval=0))
    _record(neighbour, 11)
    neighbour.save()
    neighbour_bytes = sibling.read_bytes()

    real_open = open
    denied = {path, sibling}

    def denied_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and Path(file) in denied:
            raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    with monkeypatch.context() as inner:
        inner.setattr("builtins.open", denied_open)
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))

    _record(toin, 99)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin.save()

    assert toin._dirty is True
    assert path.read_bytes() == configured_bytes  # the two patterns survive
    assert sibling.read_bytes() == neighbour_bytes
    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert len(restarted._patterns) == 2


def test_save_waits_when_the_legacy_store_could_not_be_loaded(
    tmp_path, monkeypatch, caplog
) -> None:
    """A denied pre-upgrade read must not be replaced by a fresh sibling store.

    With no sibling, the legacy file is the only history. Saving after a denied
    read would create the versioned store with the new observation alone and
    hide both legacy patterns on the next start.
    """
    path = tmp_path / "toin.json"
    _legacy_v2_store(path, range(2))
    legacy_bytes = path.read_bytes()

    real_open = open

    def denied_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and Path(file) == path:
            raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    with monkeypatch.context() as inner:
        inner.setattr("builtins.open", denied_open)
        toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))

    _record(toin, 99)

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin.save()

    assert toin._dirty is True
    assert not _current_store_path(path).exists()  # no fresh store created
    assert path.read_bytes() == legacy_bytes

    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert len(restarted._patterns) == 2


def test_routing_survives_a_sibling_read_that_only_now_succeeds(tmp_path, monkeypatch) -> None:
    """Two denied opens must not leave the writer stuck on a foreign sibling.

    Startup denies both sibling opens briefly, then access returns during the
    load. The pending routing decision has to hold until the configured history
    is loaded and its owner verified, and then resume saving there: clearing it
    as soon as the sibling parses refuses every later save.
    """
    path = tmp_path / "toin.v3.json"
    path.write_text(json.dumps(_saved_store(path, 2)), encoding="utf-8", newline="\n")

    sibling = tmp_path / "toin.v3.json.v3"
    neighbour = ToolIntelligenceNetwork(TOINConfig(storage_path=str(sibling), auto_save_interval=0))
    _record(neighbour, 11)
    neighbour.save()
    neighbour_bytes = sibling.read_bytes()

    _deny_sibling_opens(monkeypatch, sibling, 2)

    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert len(restarted._patterns) == 2  # the configured history loaded

    _record(restarted, 99)
    restarted.save()

    assert restarted._dirty is False
    assert sibling.read_bytes() == neighbour_bytes
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["patterns"]) == 3
    assert _signature(99).structure_hash in json.dumps(saved)

    again = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert len(again._patterns) == 3


def test_first_save_creates_the_absent_configured_store_next_to_a_foreign_sibling(
    tmp_path, monkeypatch
) -> None:
    """A foreign sibling must not block the very first save at an absent path.

    The sibling is denied at startup, so writes are routed there to protect a
    possible migration. It turns out to be another configured path's store and
    the configured name is confirmed absent: nothing waits anywhere, so the
    configured store is created exclusively and the neighbour is untouched.
    """
    path = tmp_path / "toin.v3.json"
    sibling = tmp_path / "toin.v3.json.v3"
    neighbour = ToolIntelligenceNetwork(TOINConfig(storage_path=str(sibling), auto_save_interval=0))
    _record(neighbour, 11)
    neighbour.save()
    neighbour_bytes = sibling.read_bytes()
    assert not path.exists()

    _deny_sibling_opens(monkeypatch, sibling, 2)

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert toin._patterns == {}  # nothing to read anywhere

    _record(toin, 99)
    toin.save()
    toin.save()  # the second save must replace the store it created

    assert toin._dirty is False
    assert path.exists()
    assert sibling.read_bytes() == neighbour_bytes
    assert _signature(99).structure_hash in path.read_text(encoding="utf-8")

    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(path), auto_save_interval=0))
    assert len(restarted._patterns) == 1


def test_oversized_foreign_sibling_leaves_the_configured_name_writable(tmp_path) -> None:
    """A header naming another owner is a verdict, not an unverifiable migration.

    Above the load limit the sibling's body cannot be parsed, but its header
    still identifies the owner. With a confirmed foreign owner and an absent
    configured store, the configured name stays writable and its first
    publication is an exclusive create.
    """
    sibling = tmp_path / "toin.v3.json.v3"
    configured = tmp_path / "toin.v3.json"
    padding = "x" * (5117 - len('{"version":"3.0","owner":"another-path","patterns":{}}'))
    sibling.write_text(
        json.dumps({"version": "3.0", "owner": "another-path", "patterns": {}, "pad": padding}),
        encoding="utf-8",
        newline="\n",
    )
    size = sibling.stat().st_size
    neighbour_bytes = sibling.read_bytes()

    for cap in (size, size - 1):
        backend = FileSystemTOINBackend(str(configured), max_load_bytes=cap, store_version="3.0")
        assert backend.load() == {}
        backend.save({"version": "3.0", "patterns": {"unknown|unknown|aaaa": {"count": 1}}})
        assert configured.exists(), f"cap={cap} left the configured store absent"
        assert sibling.read_bytes() == neighbour_bytes
        reloaded = FileSystemTOINBackend(str(configured), max_load_bytes=cap, store_version="3.0")
        assert reloaded.load()["patterns"], f"cap={cap} did not read the configured store back"
        configured.unlink()


def test_non_object_store_is_treated_as_malformed(tmp_path, caplog) -> None:
    """Valid JSON that is not an object holds no history, not an attribute error."""
    path = tmp_path / "toin.v3.json"
    path.write_text("[]", encoding="utf-8", newline="\n")

    backend = FileSystemTOINBackend(str(path), store_version="3.0")
    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.backends.filesystem"):
        assert backend.load() == {}
    assert backend.loaded_pre_upgrade is False


def test_oversized_own_migration_survives_an_archived_rollback_copy(tmp_path) -> None:
    """An oversized sibling that is ours keeps the writes, whatever the fields say.

    The header is read from a bounded prefix, so ``version`` and ``owner`` may
    land in either order. Only an owner naming another configured path is a
    foreign verdict; our own owner with a version outside the prefix is still
    this path's migration, so the writes must not move to the configured name
    and fork the history.
    """
    configured = tmp_path / "toin.v3.json"
    configured.write_text(
        json.dumps({"version": "2.0", "patterns": {"seed": {"count": 1}}}),
        encoding="utf-8",
        newline="\n",
    )
    payload = {"patterns": {"old": {"padding": "x" * 5000}}, "version": "3.0"}
    FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10000).save(payload)

    sibling = configured.with_name(configured.name + ".v3")
    configured.rename(tmp_path / "archived.json")
    size = sibling.stat().st_size

    capped = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=size - 1)
    assert capped.load() == {}
    # Routing must stay on the oversized migration, where the size limit
    # refuses the write instead of forking the history at the configured name.
    with pytest.raises(ValueError, match="exceeds the configured size limit"):
        capped.save({"version": "3.0", "patterns": {"new": {"count": 1}}})
    assert not configured.exists()

    restored = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=size)
    data = restored.load()
    assert "old" in json.dumps(data)  # the migrated history is intact
    assert "new" not in json.dumps(data)


def test_archive_restart_with_a_lowered_cap_keeps_the_migrated_store(tmp_path) -> None:
    """A lowered load limit must not reroute writes away from the migrated store.

    Migrated stores are recognised by their owner stamp, and reading that
    stamp is capped by ``max_storage_bytes``. An operator who archives the
    rollback copy and restarts with a smaller limit than the store's size
    would fail that evidence check, see no configured file, and save a fresh
    history at the configured name beside the records it already had. The
    oversized sibling stays the active target instead, and save() refuses to
    rewrite it until the limit is raised again.
    """
    path = tmp_path / "toin.v3.json"
    data = _saved_store(path, 2)
    data["version"] = "2.0"
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    path.write_bytes(path.read_bytes() + b" " * 20_000)

    first = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(path), max_storage_bytes=40_000, auto_save_interval=0)
    )
    assert len(first._patterns) == 2
    _record(first, 99)
    first.save()
    migrated = first._backend.path
    assert migrated != path

    # Operator archives the rollback copy, then restarts under a limit the
    # migrated store already exceeds.
    archived = tmp_path / "archive" / path.name
    archived.parent.mkdir()
    path.rename(archived)
    before = migrated.read_bytes()
    assert len(before) > 256

    second = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(path), max_storage_bytes=256, auto_save_interval=0)
    )
    assert second._backend.path == migrated
    assert second._patterns == {}  # over the limit: not parsed, not imported

    _record(second, 100)
    with pytest.raises(ValueError):
        second._backend.save({"version": "3.0", "owner": second._backend._owner_token()})

    # No second history was started beside the migrated store.
    assert not path.exists()
    assert migrated.read_bytes() == before

    restarted = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(path), max_storage_bytes=40_000, auto_save_interval=0)
    )
    assert restarted._backend.path == migrated
    assert len(restarted._patterns) == 3  # the two seeded + the one saved before archival


def test_version_probe_respects_the_size_limit(tmp_path, monkeypatch) -> None:
    """Startup must not parse an oversized version-named store to probe it."""
    import headroom.telemetry.backends.filesystem as filesystem

    path = tmp_path / "toin.v3.json"
    path.write_text(json.dumps({"version": "2.0", "patterns": {}}), encoding="utf-8", newline="\n")
    path.write_bytes(path.read_bytes() + b" " * 10_000)
    original = path.read_bytes()

    parsed: list[str] = []
    real_load = filesystem.json.load

    def counting_load(fp, *args, **kwargs):
        parsed.append(str(getattr(fp, "name", fp)))
        return real_load(fp, *args, **kwargs)

    monkeypatch.setattr(filesystem.json, "load", counting_load)
    backend = FileSystemTOINBackend(str(path), max_load_bytes=100, store_version="3.0")

    # The oversized candidate was never parsed; writes are redirected to the
    # ownership-checked sibling and the oversized file is preserved untouched
    # as the rollback view.
    assert backend.path != path
    assert backend._pre_upgrade_path == path
    assert backend.load() == {}
    assert path.read_bytes() == original
    assert not any(name.endswith("toin.v3.json") for name in parsed)


def test_oversized_legacy_store_preserves_old_data_and_persists_new_learning(
    tmp_path,
) -> None:
    """An oversized legacy store must not block persistence of fresh records.

    The oversized file is preserved byte-for-byte, new learning is saved to
    the ownership-checked sibling, and a restart with the same configuration
    rediscovers that sibling instead of losing the records.
    """
    path = tmp_path / "toin.v3.json"
    data = _saved_store(path, 2)
    data["version"] = "2.0"
    path.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    path.write_bytes(path.read_bytes() + b" " * 20_000)
    original = path.read_bytes()

    # The limit fits a fresh record store but not the padded legacy file.
    toin = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(path), max_storage_bytes=4000, auto_save_interval=0)
    )
    assert toin._patterns == {}  # oversized store not imported
    _record(toin, 50)
    toin.save()

    sibling = toin._backend.path
    assert sibling != path
    assert path.read_bytes() == original
    restarted = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(path), max_storage_bytes=4000, auto_save_interval=0)
    )
    assert restarted._backend.path == sibling
    assert _signature(50).structure_hash in {
        pattern.tool_signature_hash for pattern in restarted._patterns.values()
    }


@pytest.mark.windows_newline
def test_case_alias_spelling_shares_one_store(tmp_path) -> None:
    """On a case-insensitive volume, a case-alias spelling must not fork the store.

    The owner identity is case-normalized there, so the version check has to
    be as well: ``TOIN.V3.JSON`` must be recognized as already versioned and
    resolve to the same owner as ``toin.v3.json``. On a case-sensitive
    filesystem the spellings are genuinely different files and stay distinct.
    """
    lower = tmp_path / "toin.v3.json"
    lower.write_text(json.dumps({"version": "3.0", "patterns": {}}), encoding="utf-8", newline="\n")
    (tmp_path / "case_probe").write_text("x", encoding="utf-8")
    if not (tmp_path / "CASE_PROBE").exists():
        pytest.skip("case-sensitive filesystem: the alias is a different file by design")

    backend = FileSystemTOINBackend(str(tmp_path / "TOIN.V3.JSON"), store_version="3.0")

    # Recognized as already versioned: written in place, no sibling derived.
    assert backend.path == tmp_path / "TOIN.V3.JSON"
    assert backend._pre_upgrade_path is None
    twin = FileSystemTOINBackend(str(lower), store_version="3.0")
    assert backend._owner_token() == twin._owner_token()
    assert twin.load() == {"version": "3.0", "patterns": {}}


def test_mixed_case_version_marker_on_case_sensitive_volume(tmp_path) -> None:
    """A mixed-case version marker is recognized on case-sensitive volumes too.

    The lowered comparison means ``toin.V3.json`` is treated as already
    versioned everywhere; on a case-sensitive volume that spelling is its
    own file, written in place with no sibling and no pre-upgrade source.
    """
    (tmp_path / "case_probe").write_text("x", encoding="utf-8")
    if (tmp_path / "CASE_PROBE").exists():
        pytest.skip("case-insensitive volume: covered by the case-alias test")

    path = tmp_path / "toin.V3.json"
    path.write_text(json.dumps({"version": "3.0", "patterns": {}}), encoding="utf-8", newline="\n")

    backend = FileSystemTOINBackend(str(path), store_version="3.0")

    assert backend.path == path
    assert backend._pre_upgrade_path is None
    assert not (tmp_path / "toin.V3.v3.json").exists()


@pytest.mark.windows_newline
def test_case_sensitive_volume_keeps_distinct_owners_across_a_symlink(tmp_path, caplog) -> None:
    """Case-variant configured paths on a case-sensitive volume are distinct proxies.

    Folding the owner identity unconditionally would let a second proxy whose
    configured path differs only in case import — and then overwrite — the
    first proxy's history through a symlink between the two stores. The
    identity stays exact where the volume says the spellings differ.
    """
    (tmp_path / "case_probe").write_text("x", encoding="utf-8")
    if (tmp_path / "CASE_PROBE").exists():
        pytest.skip("case-insensitive volume: the alias spellings are one store by design")

    first = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(tmp_path / "team.json"), auto_save_interval=0)
    )
    _record(first, 0)
    first.save()
    store = first._backend.path
    assert store == tmp_path / "team.v3.json"

    link = tmp_path / "Team.v3.json"
    try:
        link.symlink_to(store)
    except OSError:
        pytest.skip("symlink creation unavailable on this platform/user")

    second = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(tmp_path / "Team.json"), auto_save_interval=0)
    )
    # The first proxy's history must not be imported as the second's own.
    assert second._patterns == {}
    before = store.read_bytes()
    _record(second, 1)
    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        second.save()
    # Its save must not replace the link: assert at the alias, since an
    # atomic save over the alias leaves the target's bytes unchanged.
    assert link.is_symlink()
    assert store.read_bytes() == before
    assert any(getattr(record, "event", None) == "toin_save_failed" for record in caplog.records)


@pytest.mark.windows_newline
def test_case_probe_cannot_be_redirected_onto_a_victim_file(tmp_path) -> None:
    """The probe's write must not follow a symlink pre-planted at a predictable name.

    A local writer of the store directory used to be able to plant
    ``.headroom_case_probe_<pid>`` as a symlink and have the proxy truncate
    the target with its own permissions. The probe now creates its file
    exclusively under an unpredictable name, so a planted name is never
    written through.
    """
    victim = tmp_path / "victim.txt"
    victim.write_text("do not truncate", encoding="utf-8", newline="\n")
    planted = tmp_path / f".headroom_case_probe_{os.getpid()}"
    try:
        planted.symlink_to(victim)
    except OSError:
        pytest.skip("symlink creation unavailable on this platform/user")

    _volume_is_case_insensitive(tmp_path)

    assert victim.read_text(encoding="utf-8") == "do not truncate"


def test_hardlink_at_case_variant_spelling_is_not_insensitive_evidence(
    tmp_path, monkeypatch
) -> None:
    """A hardlink is a second directory entry sharing an inode, not a folded one.

    A local writer of the store directory can hardlink an existing entry
    under the case-variant spelling: two entries, one inode. Classification
    that asked ``os.path.samefile`` read that as one folded entry and called
    a case-sensitive volume insensitive — folding two proxies' owner
    identities into one store. Comparing the names *listed* in the directory
    separates the entries without consulting file identity at all.
    """
    monkeypatch.setattr(fs_backend_module, "_case_insensitive_volumes", {})

    target = tmp_path / "store.json"
    target.write_text("{}", encoding="utf-8", newline="\n")
    variant = tmp_path / "Store.json"
    try:
        os.link(target, variant)
    except OSError:
        pytest.skip("hardlinks unavailable on this filesystem/volume")

    # Watch the probe itself: it unlinks its file, so leftover-file checks pass
    # whether or not it ran.
    probes: list[str] = []
    real_mkstemp = fs_backend_module.tempfile.mkstemp

    def recording_mkstemp(*args, **kwargs):
        probes.append("probe")
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(fs_backend_module.tempfile, "mkstemp", recording_mkstemp)

    result = _volume_is_case_insensitive(tmp_path)

    # Classified from the listed names: False, with no probe written.
    assert result is False
    assert probes == [], "classification wrote a probe instead of reading the listing"
    assert list(tmp_path.glob(".headroom_case_probe*")) == []

    first = FileSystemTOINBackend(str(target))
    second = FileSystemTOINBackend(str(variant))
    assert first._owner_token() != second._owner_token()


def test_two_listed_case_spellings_are_distinct_entries(tmp_path, monkeypatch) -> None:
    """Two spellings listed in the directory are two entries: no folding."""
    (tmp_path / "store.json").write_text("{}", encoding="utf-8", newline="\n")
    (tmp_path / "probe_case").write_text("x", encoding="utf-8", newline="\n")
    if (tmp_path / "PROBE_CASE").exists():
        pytest.skip("case-insensitive volume: both spellings are one entry by design")
    (tmp_path / "Store.json").write_text("{}", encoding="utf-8", newline="\n")
    monkeypatch.setattr(fs_backend_module, "_case_insensitive_volumes", {})

    assert _volume_is_case_insensitive(tmp_path) is False


def test_two_listed_case_spellings_answer_without_a_write(tmp_path, monkeypatch) -> None:
    """Both spellings listed is proof, so the probe file must not be created.

    That evidence lives in a read-only branch: falling through to the write
    probe would fail on a readable-but-unwritable directory (None instead of
    False) and write the probe a read-only path forbids.
    """
    (tmp_path / "store.json").write_text("{}", encoding="utf-8", newline="\n")
    (tmp_path / "probe_case").write_text("x", encoding="utf-8", newline="\n")
    if (tmp_path / "PROBE_CASE").exists():
        pytest.skip("case-insensitive volume: both spellings are one entry by design")
    (tmp_path / "Store.json").write_text("{}", encoding="utf-8", newline="\n")
    monkeypatch.setattr(fs_backend_module, "_case_insensitive_volumes", {})

    def no_write(*args, **kwargs):
        pytest.fail("probe file created although the listing already answered")

    monkeypatch.setattr(fs_backend_module.tempfile, "mkstemp", no_write)

    assert _volume_is_case_insensitive(tmp_path) is False


@pytest.mark.windows_newline
def test_case_classification_from_existing_entries_writes_nothing(tmp_path, monkeypatch) -> None:
    """An existing entry classifies the volume without any write.

    A readable-but-unwritable store directory (a macOS reader without write
    access) must still be classified, or the reader hashes a different
    owner identity than the writer stamped and rejects its own saved store.
    Writes are forbidden outright, so the test fails if classification ever
    falls through to the probe.
    """
    (tmp_path / "store.json").write_text("{}", encoding="utf-8", newline="\n")

    def refuse_write(*args, **kwargs):
        raise OSError("writes are forbidden during classification")

    monkeypatch.setattr(Path, "mkdir", refuse_write)
    monkeypatch.setattr(Path, "write_text", refuse_write)

    result = _volume_is_case_insensitive(tmp_path)

    assert result in (True, False)  # measured, not unknown
    assert list(tmp_path.glob(".headroom_case_probe*")) == []


@pytest.mark.windows_newline
def test_unicode_basename_does_not_spoof_case_sensitivity(tmp_path) -> None:
    """Case classification must not expand Unicode characters.

    Python's ``str.upper()`` maps ``ß`` to ``SS`` one-to-many, but volumes
    fold case one-to-one: on an insensitive NTFS volume a missing
    ``STRASSE.V3.JSON`` spelling is not evidence of case sensitivity. The
    variant comparison flips a single ASCII letter instead, so the
    classification of a directory holding only ``Straße.v3.json`` stays
    measured, and a saved store is not disowned on restart.
    """
    (tmp_path / "case_probe").write_text("x", encoding="utf-8", newline="\n")
    if not (tmp_path / "CASE_PROBE").exists():
        pytest.skip("case-sensitive volume: the spelling genuinely is a different file")
    (tmp_path / "case_probe").unlink()

    (tmp_path / "Straße.v3.json").write_text("{}", encoding="utf-8", newline="\n")

    assert _volume_is_case_insensitive(tmp_path) is True


@pytest.mark.windows_newline
def test_unicode_configured_path_survives_restart_on_insensitive_volume(
    tmp_path, monkeypatch
) -> None:
    """Save and reopen a store whose configured basename expands under upper()."""
    (tmp_path / "case_probe").write_text("x", encoding="utf-8", newline="\n")
    if not (tmp_path / "CASE_PROBE").exists():
        pytest.skip("case-sensitive volume: the spelling genuinely is a different file")
    (tmp_path / "case_probe").unlink()

    toin = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(tmp_path / "Straße.json"), auto_save_interval=0)
    )
    _record(toin, 0)
    toin.save()

    # A fresh process would measure the directory with the Unicode store
    # already present; drop the cache the first save populated so the
    # restart exercises the read-only classification path.
    monkeypatch.setattr(fs_backend_module, "_case_insensitive_volumes", {})

    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(tmp_path / "Straße.json")))
    assert restarted._patterns


def test_ownerless_legacy_sibling_is_not_adopted(tmp_path) -> None:
    """A legacy store at the derived sibling belongs to another proxy.

    Reusing an existing alternate store requires positive evidence of the
    migration: the expected layout version and this configured path's owner
    stamp. An ownerless sibling is left untouched and the fresh store is
    written at the configured name.
    """
    configured = tmp_path / "toin.v3.json"
    sibling = tmp_path / "toin.v3.json.v3"
    legacy = _saved_store(sibling, 2)
    legacy["version"] = "2.0"
    sibling.write_text(json.dumps(legacy), encoding="utf-8", newline="\n")
    before = sibling.read_bytes()

    toin = ToolIntelligenceNetwork(TOINConfig(storage_path=str(configured), auto_save_interval=0))
    assert toin._patterns == {}  # the legacy sibling was not imported
    _record(toin, 7)
    toin.save()

    assert toin._backend.path == configured
    assert sibling.read_bytes() == before
    saved = json.loads(configured.read_text(encoding="utf-8"))
    assert saved["version"] == "3.0"
    restarted = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(configured), auto_save_interval=0)
    )
    assert _signature(7).structure_hash in {
        pattern.tool_signature_hash for pattern in restarted._patterns.values()
    }


def test_save_replaces_a_symlink_without_orphaning_the_store(tmp_path) -> None:
    """An atomic save replaces the link, so the owner token must name the link.

    ``_owner`` used to resolve through the symlink to its target; the save
    replaced the link with a regular file stamped with the target's token and
    the next start rejected its own store.
    """
    target = tmp_path / "store.json"
    # A v3-shaped store behind the link: the version probe must see the
    # current layout, not a legacy one, or the backend migrates to a sibling
    # and never touches the link.
    target.write_text(
        json.dumps({"version": "3.0", "patterns": {}}), encoding="utf-8", newline="\n"
    )
    # A version-like configured name is written in place, so the active
    # write path is the symlink itself (an unversioned name would save to
    # the .v3 sibling and never touch the link).
    link = tmp_path / "toin.v3.json"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation unavailable on this platform/user")

    first = ToolIntelligenceNetwork(TOINConfig(storage_path=str(link), auto_save_interval=0))
    _record(first, 0)
    first.save()

    # The link was replaced by a regular file at the configured name.
    assert link.is_symlink() is False
    restarted = ToolIntelligenceNetwork(TOINConfig(storage_path=str(link), auto_save_interval=0))
    assert restarted._patterns  # own store accepted, not rejected as foreign


def test_filesystem_backend_writes_compact_json(tmp_path) -> None:
    path = tmp_path / "toin.json"
    FileSystemTOINBackend(str(path)).save({"patterns": {"a": {"value": 1}}})

    assert "\n" not in path.read_text(encoding="utf-8")
    assert "  " not in path.read_text(encoding="utf-8")


@pytest.mark.windows_newline
def test_filesystem_backend_writes_pin_lf(monkeypatch, tmp_path) -> None:
    import headroom.telemetry.backends.filesystem as filesystem

    calls: list[dict] = []
    real_open = open

    def recording_open(fd, *args, **kwargs):
        calls.append(kwargs)
        return real_open(fd, *args, **kwargs)

    monkeypatch.setattr(filesystem, "open", recording_open, raising=False)
    FileSystemTOINBackend(str(tmp_path / "toin.json")).save({"patterns": {}})

    # Artifact bytes alone cannot detect a missing newline pin on POSIX.
    assert [call.get("newline") for call in calls] == ["\n"]


def test_filesystem_backend_skips_oversized_store(tmp_path) -> None:
    path = tmp_path / "toin.json"
    path.write_text("x" * 100, encoding="utf-8")

    backend = FileSystemTOINBackend(str(path), max_load_bytes=10)
    assert backend.load() == {}
    assert path.exists()


def test_filesystem_backend_preserves_oversized_store_on_save(tmp_path) -> None:
    path = tmp_path / "toin.json"
    original = b'{"patterns":{"existing":{"value":1}}}'
    path.write_bytes(original)
    backend = FileSystemTOINBackend(str(path), max_load_bytes=len(original) - 1)

    assert backend.load() == {}
    with pytest.raises(ValueError, match="limit"):
        backend.save({})

    assert path.read_bytes() == original
    assert list(tmp_path.glob(".toin_*.tmp")) == []


@pytest.mark.parametrize("existing", [False, True], ids=["new_store", "existing_store"])
def test_filesystem_backend_rejects_oversized_output(tmp_path, existing) -> None:
    path = tmp_path / "toin.json"
    original = b"{}"
    if existing:
        path.write_bytes(original)
    data = {"value": "x" * 100}
    limit = len(json.dumps(data, separators=(",", ":")).encode("utf-8")) - 1
    backend = FileSystemTOINBackend(str(path), max_load_bytes=limit)

    with pytest.raises(ValueError, match="limit"):
        backend.save(data)

    if existing:
        assert path.read_bytes() == original
    else:
        assert not path.exists()
    assert list(tmp_path.glob(".toin_*.tmp")) == []


def test_filesystem_backend_accepts_exact_byte_limit(tmp_path) -> None:
    path = tmp_path / "toin.json"
    data = {"value": "雪"}
    serialized = json.dumps(data, separators=(",", ":")).encode("utf-8")
    backend = FileSystemTOINBackend(str(path), max_load_bytes=len(serialized))

    backend.save(data)
    assert path.read_bytes() == serialized
    assert backend.load() == data
    # An existing file at the boundary can still be replaced.
    backend.save({})
    assert backend.load() == {}


def test_filesystem_backend_zero_byte_limit_rejects_output(tmp_path) -> None:
    path = tmp_path / "toin.json"
    backend = FileSystemTOINBackend(str(path), max_load_bytes=0)

    with pytest.raises(ValueError, match="limit"):
        backend.save({})

    assert not path.exists()
    assert list(tmp_path.glob(".toin_*.tmp")) == []


def test_filesystem_backend_without_byte_limit_allows_growth(tmp_path) -> None:
    path = tmp_path / "toin.json"
    backend = FileSystemTOINBackend(str(path), max_load_bytes=None)
    backend.save({"value": "x" * 100})
    data = {"value": "x" * 200}

    backend.save(data)

    assert backend.load() == data


@pytest.mark.parametrize("oversized_on_load", [True, False], ids=["load_rejected", "store_grows"])
def test_toin_size_rejection_preserves_store_and_dirty_state(
    tmp_path, caplog, oversized_on_load
) -> None:
    base = tmp_path / "toin.json"
    path = _current_store_path(base)
    data = _saved_store(path, 3 if oversized_on_load else 1)
    # This proxy's own store: stamped with the configured path's owner.
    owner = FileSystemTOINBackend(str(base))._owner_token()
    path.write_text(json.dumps({"owner": owner, **data}), encoding="utf-8", newline="\n")
    original = path.read_bytes()
    limit = len(original) - 1 if oversized_on_load else len(original) + 128
    toin = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(base), max_storage_bytes=limit, auto_save_interval=0)
    )
    assert len(toin._patterns) == (0 if oversized_on_load else 1)
    _record(toin, 99)
    last_save_time = toin._last_save_time

    with caplog.at_level(logging.WARNING, logger="headroom.telemetry.toin"):
        toin.save()

    assert path.read_bytes() == original
    assert toin._dirty
    assert toin._last_save_time == last_save_time
    assert list(tmp_path.glob(".toin_*.tmp")) == []
    [warning] = [r for r in caplog.records if getattr(r, "event", None) == "toin_save_failed"]
    assert warning.error_type == "ValueError"


def test_retained_archive_with_intermediate_cap_keeps_the_migrated_store(
    tmp_path, monkeypatch
) -> None:
    """A cap change must not switch the active history back to the archive.

    The configured path ``toin.v3.json`` holds a current-layout store this
    proxy wrote. A tighter cap later redirected writes to the derived sibling
    ``toin.v3.json.v3``, which then grew past the cap while the configured copy
    stayed frozen as the retained archive. On restart at a cap that fits the
    archive but not the sibling, the sibling must stay the active target:
    routing back to the archive forks the history, and a save would rewrite the
    archive with records that no longer match the migrated store.
    """
    configured = tmp_path / "toin.v3.json"
    sibling = tmp_path / "toin.v3.json.v3"

    # Current-layout store this proxy wrote at the configured name.
    first = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(configured), max_storage_bytes=100_000, auto_save_interval=0)
    )
    for index in range(40):
        _record(first, index)
    first.save()
    assert first._backend.path == configured
    archived_bytes = configured.read_bytes()

    # A tighter cap redirects writes to the sibling, where a smaller store fits.
    second = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(configured), max_storage_bytes=3000, auto_save_interval=0)
    )
    assert len(archived_bytes) > 3000
    assert second._backend.path == sibling
    _record(second, 100)
    second.save()
    assert sibling.exists()

    # Once the limit is raised again the sibling grows past the archive.
    third = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(configured), max_storage_bytes=100_000, auto_save_interval=0)
    )
    for index in range(41):
        _record(third, index)
    third.save()
    migrated = third._backend.path
    assert migrated == sibling
    assert configured.read_bytes() == archived_bytes  # archive untouched
    sibling_bytes = migrated.read_bytes()

    # Intermediate cap: fits the archive, not the sibling.
    intermediate = len(sibling_bytes) - 1
    assert intermediate > len(archived_bytes)

    parsed: list[str] = []
    real_load = fs_backend_module.json.load

    def counting_load(fp, *args, **kwargs):
        parsed.append(str(getattr(fp, "name", fp)))
        return real_load(fp, *args, **kwargs)

    monkeypatch.setattr(fs_backend_module.json, "load", counting_load)
    fourth = ToolIntelligenceNetwork(
        TOINConfig(
            storage_path=str(configured), max_storage_bytes=intermediate, auto_save_interval=0
        )
    )
    assert fourth._backend.path == migrated, f"expected {migrated}, got {fourth._backend.path}"
    # Ownership came from the bounded header prefix: the oversized sibling was
    # never parsed, only its leading bytes were read.
    assert not any(name.endswith(sibling.name) for name in parsed)
    assert fourth._patterns == {}  # over the limit: not parsed, not imported

    # Save refuses to rewrite the oversized migrated store...
    _record(fourth, 200)
    with pytest.raises(ValueError):
        fourth._backend.save({"version": "3.0", "owner": fourth._backend._owner_token()})

    # ...and nothing was written at or beside the configured name.
    assert configured.read_bytes() == archived_bytes
    assert migrated.read_bytes() == sibling_bytes
    assert not (tmp_path / "toin.v3.json.v3.v3").exists()

    # Raising the limit again reads the migrated records, not the archive.
    restarted = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(configured), max_storage_bytes=100_000, auto_save_interval=0)
    )
    assert restarted._backend.path == migrated
    assert len(restarted._patterns) == 42  # 1 archived + 41 migrated
    assert _signature(40).structure_hash in {
        pattern.tool_signature_hash for pattern in restarted._patterns.values()
    }


@pytest.mark.parametrize(
    "closing_byte",
    [None, 4096, 4097],
    ids=["version_first", "patterns_first_within_prefix", "patterns_first_past_prefix"],
)
def test_oversized_owned_migration_stays_active_beside_a_retained_archive(
    tmp_path, closing_byte, monkeypatch
) -> None:
    """An owned oversized sibling keeps the writes while its v3 archive remains.

    A padded snapshot at ``toin.v3.json`` became the rollback view when a
    tighter cap redirected writes to ``toin.v3.json.v3``. The sibling later
    grows past the cap and is written with ``patterns`` before ``version``,
    which can push the version quote beyond the bounded header prefix while
    the owner stamp stays readable. Routing must still recognise it as this
    path's migration, and destination classification must agree, instead of
    falling back to the archive and replacing it (losing the sibling's records
    on the next full-cap start). A single denied header open is retried and
    must not be mistaken for an ownerless header either.
    """
    configured = tmp_path / "toin.v3.json"
    sibling = tmp_path / "toin.v3.json.v3"

    # Seed the archive with a padded current-layout snapshot.
    FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10_000).save(
        {"version": "3.0", "patterns": {"seed": {"padding": "x" * 1400}}}
    )
    archive_bytes = configured.read_bytes()
    assert 500 < len(archive_bytes) < 4096

    # A tighter cap redirected writes to the sibling, where a small store fits.
    low = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=500)
    assert low.path == sibling
    low.save({"version": "3.0", "patterns": {"active": {"count": 1}}})

    # With a generous cap the sibling is active; grow it past the header prefix,
    # either with ``version`` first or with the padded ``patterns`` before it.
    wide = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10_000)
    assert wide.path == sibling
    wide.load()
    owner = wide._owner_token()
    if closing_byte is None:
        payload = {"version": "3.0", "patterns": {"pad": {"padding": "x" * 4200}}}
        serialized = json.dumps({"owner": owner, **payload}, separators=(",", ":"))
        end = serialized.index('"version":"3.0"') + len('"version":"3.0"')
        assert end < 4096
    else:
        payload = {}
        for padding in range(3000, 6000):
            candidate = {"patterns": {"pad": {"padding": "x" * padding}}, "version": "3.0"}
            serialized = json.dumps({"owner": owner, **candidate}, separators=(",", ":"))
            end = serialized.index('"version":"3.0"') + len('"version":"3.0"')
            if end == closing_byte:
                payload = candidate
                break
        assert payload, f"no padding places the version quote at byte {closing_byte}"
    wide.save(payload)
    sibling_bytes = sibling.read_bytes()
    assert len(sibling_bytes) > 4096

    # Reopen one byte below the sibling size: the archive fits, the sibling does
    # not. It must stay the active target and refuse the unsafe write.
    if closing_byte is None:
        # The version-first header open is denied once: a failed read is not a
        # readable ownerless header, and the owned sibling must stay routed.
        _deny_sibling_opens(monkeypatch, sibling, 1)
    tight = FileSystemTOINBackend(
        str(configured), store_version="3.0", max_load_bytes=len(sibling_bytes) - 1
    )
    assert tight.path == sibling
    assert tight.load() == {}  # oversized: the archive is not imported
    with pytest.raises(ValueError, match="exceeds the configured size limit"):
        tight.save({"version": "3.0", "patterns": {"new": {"count": 2}}})

    # Both files are left exactly as they were.
    assert configured.read_bytes() == archive_bytes
    assert sibling.read_bytes() == sibling_bytes

    # Raising the cap again reads the active sibling, not the archive.
    restored = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10_000)
    assert restored.path == sibling
    data = restored.load()
    assert "pad" in data["patterns"]
    assert "new" not in data["patterns"]


@pytest.mark.parametrize("owner_kind", ["ours", "foreign"])
def test_denied_oversized_header_settles_when_readable(tmp_path, monkeypatch, owner_kind) -> None:
    """A denied oversized header is retried, never mistaken for ownerless.

    The configured archive fits the cap. The oversized sibling's header open is
    denied once at startup. When the header names this path, the sibling stays
    the protected active target; when it names another configured path, the
    loaded configured store accepts new writes and the neighbour stays intact.
    """
    configured = tmp_path / "toin.v3.json"
    sibling = tmp_path / "toin.v3.json.v3"

    FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10_000).save(
        {"version": "3.0", "patterns": {"seed": {"padding": "x" * 1400}}}
    )
    archive_bytes = configured.read_bytes()
    our_owner = FileSystemTOINBackend(str(configured), store_version="3.0")._owner_token()
    if owner_kind == "ours":
        owner = our_owner
    else:
        owner = FileSystemTOINBackend(str(sibling), store_version="3.0")._owner_token()
        assert owner != our_owner

    sibling.write_text(
        json.dumps(
            {
                "owner": owner,
                "version": "3.0",
                "patterns": {"pad": {"padding": "x" * 4200}},
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
        newline="\n",
    )
    sibling_bytes = sibling.read_bytes()
    cap = len(sibling_bytes) - 1
    assert len(archive_bytes) < cap

    _deny_sibling_opens(monkeypatch, sibling, 1)
    toin = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=cap)

    if owner_kind == "ours":
        assert toin.path == sibling
        assert toin.load() == {}  # oversized: the archive is not imported
        with pytest.raises(ValueError, match="exceeds the configured size limit"):
            toin.save({"version": "3.0", "patterns": {"new": {"count": 2}}})
        assert configured.read_bytes() == archive_bytes
        assert sibling.read_bytes() == sibling_bytes
        restored = FileSystemTOINBackend(
            str(configured), store_version="3.0", max_load_bytes=10_000
        )
        assert restored.path == sibling
        assert "pad" in restored.load()["patterns"]
    else:
        assert toin.path == configured
        loaded = toin.load()
        assert "seed" in loaded["patterns"]
        toin.save({"version": "3.0", "patterns": {"new": {"count": 2}}})
        assert "new" in json.loads(configured.read_text(encoding="utf-8"))["patterns"]
        assert sibling.read_bytes() == sibling_bytes


@pytest.mark.parametrize("denied_opens", [0, 1, 2], ids=["no_denial", "one_denial", "two_denials"])
def test_absent_configured_file_is_not_created_from_an_ownerless_oversized_header(
    tmp_path, monkeypatch, denied_opens
) -> None:
    """A recovered oversized header without a visible owner keeps the sibling.

    The retained archive is removed and the sibling's owner is moved past the
    bounded header prefix, so a recovered header shows only the version. With
    the first two opens denied, the routing recheck must not treat the missing
    owner as a foreign sibling and publish a fresh configured store: that would
    recreate ``toin.v3.json`` and orphan the sibling's history on the next
    full-cap start. The sibling stays the protected target in every case.
    """
    configured = tmp_path / "toin.v3.json"
    sibling = tmp_path / "toin.v3.json.v3"

    FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10_000).save(
        {"version": "3.0", "patterns": {"seed": {"padding": "x" * 1400}}}
    )

    low = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=500)
    assert low.path == sibling
    low.save({"version": "3.0", "patterns": {"active": {"count": 1}}})

    wide = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10_000)
    assert wide.path == sibling
    data = wide.load()
    data["patterns"]["active"]["padding"] = "x" * 4200
    data["owner"] = data.pop("owner")
    # A hand-written / older file with the owner past the bounded prefix;
    # versioned saves now always place the owner first.
    sibling.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8", newline="\n")
    sibling_bytes = sibling.read_bytes()
    assert len(sibling_bytes) > 4096
    assert b'"owner"' not in sibling_bytes[:4096]

    configured.rename(tmp_path / "archived.json")
    assert not configured.exists()

    _deny_sibling_opens(monkeypatch, sibling, denied_opens)
    tight = FileSystemTOINBackend(
        str(configured), store_version="3.0", max_load_bytes=len(sibling_bytes) - 1
    )
    assert tight.path == sibling
    assert tight.load() == {}
    with pytest.raises(ValueError):
        tight.save({"version": "3.0", "patterns": {"new": {"count": 2}}})
    assert not configured.exists()
    assert sibling.read_bytes() == sibling_bytes

    restored = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10_000)
    assert restored.path == sibling
    loaded = restored.load()
    assert "active" in loaded["patterns"]
    assert "new" not in loaded["patterns"]


@pytest.mark.parametrize("denied_opens", [0, 1], ids=["no_denial", "one_denial"])
def test_retained_archive_keeps_a_versioned_migration_with_a_reordered_owner(
    tmp_path, monkeypatch, denied_opens
) -> None:
    """A versioned save puts a caller-supplied owner back in the header prefix.

    The caller moves ``owner`` after 4200 characters of ``patterns``. Saving
    through the versioned backend must still place it first, so reopening one
    byte below the sibling size recognises the owned migration and keeps it
    active instead of loading the retained archive and replacing it.
    """
    configured = tmp_path / "toin.v3.json"
    sibling = tmp_path / "toin.v3.json.v3"

    FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10_000).save(
        {"version": "3.0", "patterns": {"seed": {"padding": "x" * 1400}}}
    )
    archive_bytes = configured.read_bytes()

    low = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=500)
    assert low.path == sibling
    low.save({"version": "3.0", "patterns": {"active": {"count": 1}}})

    wide = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10_000)
    assert wide.path == sibling
    data = wide.load()
    data["patterns"]["active"]["padding"] = "x" * 4200
    data["owner"] = data.pop("owner")
    wide.save(data)
    sibling_bytes = sibling.read_bytes()
    assert b'"owner"' in sibling_bytes[:4096]

    _deny_sibling_opens(monkeypatch, sibling, denied_opens)
    tight = FileSystemTOINBackend(
        str(configured), store_version="3.0", max_load_bytes=len(sibling_bytes) - 1
    )
    assert tight.path == sibling
    assert tight.load() == {}
    with pytest.raises(ValueError):
        tight.save({"version": "3.0", "patterns": {"new": {"count": 2}}})
    assert configured.read_bytes() == archive_bytes
    assert sibling.read_bytes() == sibling_bytes

    restored = FileSystemTOINBackend(str(configured), store_version="3.0", max_load_bytes=10_000)
    assert restored.path == sibling
    loaded = restored.load()
    assert "active" in loaded["patterns"]
    assert "new" not in loaded["patterns"]


def test_neighbor_oversized_sibling_does_not_redirect_the_configured_store(tmp_path) -> None:
    """A sibling oversized relative to this proxy's cap must not redirect writes.

    Proxy A configures ``toin.v3.json`` where its healthy store lives. Proxy B
    wrote its own bigger store at the derived sibling ``toin.v3.json.v3`` with
    a larger limit. When A's limit is smaller than B's store, the code must not
    adopt the oversized sibling — A's own configured store is healthy and
    should stay the active write target.
    """
    configured = tmp_path / "toin.v3.json"
    _saved_store(configured, 1)
    configured_size = len(configured.read_bytes())

    sibling = tmp_path / "toin.v3.json.v3"
    legacy = _saved_store(sibling, 2)
    legacy["version"] = "2.0"
    sibling.write_text(json.dumps(legacy), encoding="utf-8", newline="\n")
    sibling.write_bytes(sibling.read_bytes() + b" " * (configured_size + 1))
    assert sibling.stat().st_size > configured_size
    before = sibling.read_bytes()

    # Proxy A's cap fits A's own store but not B's oversized sibling.
    cap = configured_size + 256
    toin = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(configured), max_storage_bytes=cap, auto_save_interval=0)
    )
    assert toin._backend.path == configured
    assert len(toin._patterns) == 1  # A's own store was loaded

    _record(toin, 99)
    toin.save()
    # The backend path is still the configured store, not the sibling.
    assert toin._backend.path == configured
    # The sibling (proxy B) is untouched — not adopted, not overwritten.
    assert sibling.read_bytes() == before


def test_ownerless_export_sibling_does_not_displace_a_healthy_configured_store(
    tmp_path,
) -> None:
    """A readable current-layout store stays active without positive sibling evidence.

    ``export_patterns`` writes valid v3 data with no owner stamp, and a store's
    owner may be written outside the bounded header prefix. Missing evidence is
    not ours: adopting the oversized sibling would leave the healthy configured
    store behind a size limit that then blocks every load and save, losing new
    learning on restart. Only a positively identified migration may redirect.
    """
    configured = tmp_path / "toin.v3.json"
    _saved_store(configured, 2)  # a bare export: current layout, no owner stamp
    configured_size = len(configured.read_bytes())

    cap = configured_size + 2000  # fits the configured store and its next save
    sibling = tmp_path / "toin.v3.json.v3"
    _saved_store(sibling, 3)  # ownerless too
    sibling.write_bytes(sibling.read_bytes() + b" " * (cap + 1))
    assert sibling.stat().st_size > cap
    before = sibling.read_bytes()

    toin = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(configured), max_storage_bytes=cap, auto_save_interval=0)
    )
    # The healthy configured store remains the active target...
    assert toin._backend.path == configured
    assert len(toin._patterns) == 2

    # ...and keeps accepting new learning.
    _record(toin, 99)
    toin.save()
    assert toin._backend.path == configured
    assert len(json.loads(configured.read_text(encoding="utf-8"))["patterns"]) == 3
    # The ownerless sibling was left alone, not adopted and not overwritten.
    assert sibling.read_bytes() == before


def test_oversized_migration_sibling_redirects_only_on_matching_owner(tmp_path) -> None:
    """Positive ownership evidence decides the oversized-sibling redirect.

    This configured path's owner stamp in the sibling's bounded header adopts
    the migrated store (and save() then refuses to rewrite it); a different
    proxy's stamp leaves the healthy configured store as the write target.
    """
    configured = tmp_path / "toin.v3.json"
    owner = FileSystemTOINBackend(str(configured), store_version="3.0")._owner_token()

    healthy = ToolIntelligenceNetwork(TOINConfig(storage_path="", auto_save_interval=0))
    _record(healthy, 0)
    stored = healthy.export_patterns()
    configured.write_text(json.dumps(stored | {"owner": owner}), encoding="utf-8", newline="\n")
    configured_size = len(configured.read_bytes())
    before = configured.read_bytes()

    cap = configured_size + 2000  # fits the archive, not an oversized sibling
    sibling = tmp_path / "toin.v3.json.v3"
    sibling.write_text(json.dumps(stored | {"owner": owner}), encoding="utf-8", newline="\n")
    sibling.write_bytes(sibling.read_bytes() + b" " * (cap + 1))
    sibling_before = sibling.read_bytes()

    stamped = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(configured), max_storage_bytes=cap, auto_save_interval=0)
    )
    # Our own migration: the sibling stays the active target and refuses writes.
    assert stamped._backend.path == sibling
    assert stamped._patterns == {}  # over the limit: not parsed, not imported
    _record(stamped, 50)
    with pytest.raises(ValueError):
        stamped._backend.save({"version": "3.0", "owner": owner})
    assert sibling.read_bytes() == sibling_before
    assert configured.read_bytes() == before

    # A different proxy's stamp: the healthy configured store stays active.
    sibling.write_text(json.dumps(stored | {"owner": "0" * 64}), encoding="utf-8", newline="\n")
    sibling.write_bytes(sibling.read_bytes() + b" " * (cap + 1))

    keeper = ToolIntelligenceNetwork(
        TOINConfig(storage_path=str(configured), max_storage_bytes=cap, auto_save_interval=0)
    )
    assert keeper._backend.path == configured
    assert len(keeper._patterns) == 1


def test_a_stale_case_observation_is_not_cached(tmp_path, monkeypatch) -> None:
    """One lookup that misses a concurrent create must not pin the verdict.

    If an entry is created (or renamed) between the directory listing and the
    case-variant check, the variant does not resolve and the directory looks
    case-sensitive. Caching that observation makes the proxy reject its own
    mixed-case store on the next load and block new learning until a restart,
    so the classification is corroborated with a second listing and falls back
    to the write probe when the directory moved.
    """
    store = tmp_path / "store.json"
    store.write_text("{}", encoding="utf-8", newline="\n")
    monkeypatch.setattr(fs_backend_module, "_case_insensitive_volumes", {})

    real_iterdir = Path.iterdir
    listings: list[int] = []

    def racy_iterdir(self):
        entries = list(real_iterdir(self))
        listings.append(len(entries))
        if len(listings) == 1:
            return iter(entries)
        # The concurrent create lands between the two observations.
        return iter([*entries, tmp_path / "Store.json"])

    real_lexists = fs_backend_module.os.path.lexists
    probes: list[str] = []

    def stale_lexists(path):
        # The racing caller's view: the variant spelling does not resolve yet.
        if str(path) == str(tmp_path / "STORE.JSON") or getattr(path, "name", "").lower() in {
            "store.json"
        }:
            return False
        return real_lexists(path)

    real_mkstemp = fs_backend_module.tempfile.mkstemp

    def recording_mkstemp(*args, **kwargs):
        probes.append("probe")
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(Path, "iterdir", racy_iterdir)
    monkeypatch.setattr(fs_backend_module.os.path, "lexists", stale_lexists)
    monkeypatch.setattr(fs_backend_module.tempfile, "mkstemp", recording_mkstemp)

    _volume_is_case_insensitive(tmp_path)

    assert probes, "the stale single-spelling observation was cached without a probe"
