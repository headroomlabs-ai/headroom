from __future__ import annotations

import json
import logging
import os
import stat
import sys
from dataclasses import fields
from pathlib import Path

import pytest

from headroom.install import state
from headroom.install.models import ArtifactRecord, DeploymentManifest, ManagedMutation
from headroom.install.paths import manifest_path, profile_root, recovery_manifest_path
from headroom.install.state import (
    ManifestError,
    delete_manifest,
    delete_recovery_manifest,
    list_manifests,
    load_manifest,
    restore_recovery_manifest,
    save_manifest,
    save_recovery_manifest,
)


def _stray_temp_files(manifest_file: Path) -> list[str]:
    """Temp files a commit left beside the manifest: staging is not publish."""
    directory = manifest_file.parent
    if not directory.exists():
        return []
    return sorted(
        path.name
        for path in directory.iterdir()
        if path.name.startswith(".") and path.name.endswith(".tmp")
    )


def _manifest() -> DeploymentManifest:
    return DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        mutations=[ManagedMutation(target="env", kind="shell-block", path="x")],
        artifacts=[ArtifactRecord(kind="script", path="run-headroom.sh")],
    )


def test_save_and_load_manifest_round_trip(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _manifest()

    save_manifest(manifest)
    loaded = load_manifest("default")

    assert loaded is not None
    assert loaded.profile == "default"
    assert loaded.mutations[0].kind == "shell-block"
    assert loaded.artifacts[0].kind == "script"


def test_load_manifest_raises_manifest_error_on_corrupt_payload(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # Simulate a crash mid-write: a truncated/garbage manifest left on disk.
    profile_dir = tmp_path / ".headroom" / "deploy" / "default"
    profile_dir.mkdir(parents=True)
    (profile_dir / "manifest.json").write_text("{not json", encoding="utf-8")

    # A present-but-corrupt manifest surfaces a typed ManifestError so callers can
    # report cleanly or degrade, rather than a raw JSONDecodeError traceback.
    with pytest.raises(ManifestError):
        load_manifest("default")


def test_save_manifest_writes_atomically(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    save_manifest(_manifest())

    # No leftover temp file from the atomic write; only the manifest itself.
    profile_dir = tmp_path / ".headroom" / "deploy" / "default"
    assert sorted(p.name for p in profile_dir.iterdir()) == ["manifest.json"]
    # And the persisted manifest still round-trips.
    assert load_manifest("default") is not None


def test_recovery_manifest_preserves_mutations_and_artifacts(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _manifest()

    save_recovery_manifest(manifest)

    recovery = tmp_path / ".headroom" / "deploy" / "default.recovery.json"
    assert recovery.exists()
    payload = json.loads(recovery.read_text(encoding="utf-8"))
    assert payload["mutations"][0]["kind"] == "shell-block"
    assert payload["artifacts"][0]["kind"] == "script"
    assert load_manifest("default") is None
    delete_recovery_manifest("default")
    assert not recovery.exists()


def test_list_manifests_ignores_invalid_payloads(monkeypatch, tmp_path: Path, caplog) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    valid = _manifest()
    save_manifest(valid)

    broken_dir = tmp_path / ".headroom" / "deploy" / "broken"
    broken_dir.mkdir(parents=True)
    (broken_dir / "manifest.json").write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="headroom.install.state"):
        manifests = list_manifests()

    assert [manifest.profile for manifest in manifests] == ["default"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(str(broken_dir / "manifest.json") in message for message in warnings)
    assert not any(str(tmp_path / ".headroom" / "deploy" / "default") in m for m in warnings)


@pytest.mark.parametrize("body", ["[]", "null", "5", '"x"'])
def test_non_object_manifest_is_a_manifest_error_and_does_not_hide_good_profiles(
    monkeypatch, tmp_path: Path, caplog, body: str
) -> None:
    """Valid JSON that is not an object must not escape as a raw AttributeError."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    save_manifest(_manifest())
    bad = tmp_path / ".headroom" / "deploy" / "bad" / "manifest.json"
    bad.parent.mkdir(parents=True)
    bad.write_text(body, encoding="utf-8")

    with pytest.raises(ManifestError, match="is corrupt"):
        load_manifest("bad")

    with caplog.at_level(logging.WARNING, logger="headroom.install.state"):
        manifests = list_manifests()
    assert [m.profile for m in manifests] == ["default"]
    assert any(str(bad) in r.getMessage() for r in caplog.records)


def _broken_profile(tmp_path: Path, name: str) -> Path:
    path = tmp_path / ".headroom" / "deploy" / name / "manifest.json"
    path.parent.mkdir(parents=True)
    return path


def test_unreadable_and_malformed_manifests_get_distinct_messages(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    """A read failure must not be reported as corruption: the fix differs."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    malformed = _broken_profile(tmp_path, "malformed")
    malformed.write_text("{not json", encoding="utf-8")
    unreadable = _broken_profile(tmp_path, "unreadable")
    unreadable.write_text(json.dumps({"profile": "unreadable"}), encoding="utf-8")

    real_read_text = Path.read_text

    def read_text(self: Path, *args, **kwargs) -> str:
        if self == unreadable:
            raise PermissionError(13, "Permission denied", str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)

    with caplog.at_level(logging.WARNING, logger="headroom.install.state"):
        assert list_manifests() == []
    messages = [r.getMessage() for r in caplog.records if r.name == "headroom.install.state"]
    assert len(messages) == 2
    corrupt = next(m for m in messages if str(malformed) in m)
    unread = next(m for m in messages if str(unreadable) in m)
    assert corrupt.startswith("Skipping corrupt deployment manifest")
    assert unread.startswith("Skipping unreadable deployment manifest")
    assert "Permission denied" in unread and "permissions" in unread

    with pytest.raises(ManifestError, match="is corrupt"):
        load_manifest("malformed")
    with pytest.raises(ManifestError, match="could not be read .*Permission denied"):
        load_manifest("unreadable")


@pytest.mark.skipif(os.name != "posix", reason="mode bits decide access only on POSIX")
def test_save_manifest_keeps_manifest_owner_only(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    save_manifest(_manifest())
    path = tmp_path / ".headroom" / "deploy" / "default" / "manifest.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    # A manifest left group/world-readable is tightened on the next save.
    path.chmod(0o644)
    save_manifest(_manifest())
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def _write_manifest_with_image(profile_dir: Path, image: str) -> None:
    profile_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "profile": profile_dir.name,
        "preset": "persistent-docker",
        "runtime_kind": "docker",
        "supervisor_kind": "none",
        "scope": "user",
        "provider_mode": "manual",
        "targets": ["claude"],
        "port": 8787,
        "host": "127.0.0.1",
        "backend": "anthropic",
        "image": image,
    }
    (profile_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")


def test_load_manifest_migrates_retired_image_repo(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    profile_dir = tmp_path / ".headroom" / "deploy" / "default"
    # A manifest written before the org move still pins the retired personal
    # repo, which is frozen at 0.27.0. Loading it must rewrite the repo while
    # preserving the tag, so the deployment tracks the current image (#2426).
    _write_manifest_with_image(profile_dir, "ghcr.io/chopratejas/headroom:latest")

    loaded = load_manifest("default")

    assert loaded is not None
    assert loaded.image == "ghcr.io/headroomlabs-ai/headroom:latest"


def test_load_manifest_leaves_unrelated_image_untouched(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    profile_dir = tmp_path / ".headroom" / "deploy" / "default"
    _write_manifest_with_image(profile_dir, "ghcr.io/headroomlabs-ai/headroom:0.31.0")

    loaded = load_manifest("default")

    assert loaded is not None
    # An already-current image, and any third-party image, must pass through
    # unchanged so the migration only ever rewrites the one retired repo.
    assert loaded.image == "ghcr.io/headroomlabs-ai/headroom:0.31.0"


def test_list_manifests_migrates_retired_image_repo(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    _write_manifest_with_image(
        tmp_path / ".headroom" / "deploy" / "default",
        "ghcr.io/chopratejas/headroom:0.27.0",
    )

    manifests = list_manifests()

    assert [m.image for m in manifests] == ["ghcr.io/headroomlabs-ai/headroom:0.27.0"]


def test_delete_manifest_removes_profile_root(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _manifest()
    save_manifest(manifest)
    extra_file = tmp_path / ".headroom" / "deploy" / "default" / "runner.log"
    extra_file.write_text("log", encoding="utf-8")

    delete_manifest("default")

    assert load_manifest("default") is None
    assert not extra_file.parent.exists()


@pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="POSIX mode bits are advisory on Windows, where access is governed by ACLs",
)
def test_save_manifest_writes_owner_only(monkeypatch, tmp_path: Path) -> None:
    """`base_env` can hold a provider API key, so the manifest is 0600/0700.

    `headroom install --env ANTHROPIC_API_KEY=...` is the supported way to give
    a supervised proxy a credential (supervisors start from a bare
    environment), and the value is serialized verbatim. At the common 022 umask
    a plain write would leave a live key world-readable.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _manifest()
    manifest.base_env = {"ANTHROPIC_API_KEY": "sk-ant-api03-not-a-real-key"}

    save_manifest(manifest)

    path = manifest_path("default")
    assert "sk-ant-api03-not-a-real-key" in path.read_text(encoding="utf-8")
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="POSIX mode bits are advisory on Windows, where access is governed by ACLs",
)
def test_save_manifest_narrows_a_profile_directory_created_before_this_change(
    monkeypatch, tmp_path: Path
) -> None:
    """An upgrade must fix an existing 0755 profile directory, not only new ones."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = profile_root("default")
    root.mkdir(parents=True)
    root.chmod(0o755)

    save_manifest(_manifest())

    assert root.stat().st_mode & 0o777 == 0o700


def test_delete_recovery_manifest_removes_every_store_beside_it(
    monkeypatch, tmp_path: Path
) -> None:
    """A deleted snapshot takes its option store and rollback copy with it.

    Both hold the captured credential. A recovery snapshot deleted after a
    failed publish used to leave the previous store behind, readable.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    snapshot = _manifest()
    snapshot.provider_options = {"opencode": {"apiKey": "sk-snapshot", "_upstream_v": 2}}
    save_recovery_manifest(snapshot)

    options_file = state._provider_options_path(recovery_manifest_path("default"))
    retained_file = options_file.with_name(options_file.name + ".previous")
    retained_file.write_text(options_file.read_text(encoding="utf-8"), encoding="utf-8")
    assert retained_file.exists()

    delete_recovery_manifest("default")

    assert not recovery_manifest_path("default").exists()
    assert not options_file.exists()
    assert not retained_file.exists()


def test_delete_manifest_propagates_removal_failure(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".headroom" / "deploy" / "default"
    root.mkdir(parents=True)
    monkeypatch.setattr(
        "headroom.install.state.shutil.rmtree", lambda path: (_ for _ in ()).throw(OSError("busy"))
    )

    with pytest.raises(OSError, match="busy"):
        delete_manifest("default")


@pytest.mark.windows_newline
def test_manifest_writes_pin_lf(monkeypatch, tmp_path: Path) -> None:
    import headroom.install.state as state

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    calls: list[dict] = []
    real_fdopen = state.os.fdopen

    def fdopen(fd, *args, **kwargs):
        calls.append(kwargs)
        return real_fdopen(fd, *args, **kwargs)

    monkeypatch.setattr(state.os, "fdopen", fdopen)
    save_manifest(_manifest())
    save_recovery_manifest(_manifest())

    assert [call.get("newline") for call in calls] == ["\n", "\n"]


# DeploymentManifest fields as they stood before #4015: the reader shipped on
# main (and on the PR target) accepts exactly these and raises TypeError on any
# other keyword.
_PRE_ROLLBACK_FIELDS = frozenset(item.name for item in fields(DeploymentManifest)) - {
    "provider_options"
}


def test_saved_manifest_stays_readable_after_a_cli_rollback(monkeypatch, tmp_path: Path) -> None:
    """A manifest this build writes must load in a CLI that predates #4015.

    The previous reader does ``DeploymentManifest(**payload)`` with no tolerance
    for extra keys, so any field this build adds to the file makes every saved
    profile unreadable once the CLI is rolled back -- even one that never used
    OpenCode. The provider store therefore lives in a sidecar, and this test
    reads the saved manifest exactly the way the older CLI does.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    populated = _manifest()
    populated.provider_options = {
        "opencode": {
            "apiKey": "sk-stored",
            "_upstream": "https://api.deepseek.com/v1",
            "_upstream_v": 2,
        }
    }
    save_manifest(populated)

    text = manifest_path("default").read_text(encoding="utf-8")
    payload = json.loads(text)
    assert "provider_options" not in payload

    # The pre-#4015 reader, transcribed: reconstruct the nested records, then
    # hand every remaining key to the dataclass constructor.
    def _previous_reader(payload: dict) -> DeploymentManifest:
        payload["mutations"] = [ManagedMutation(**item) for item in payload.get("mutations", [])]
        payload["artifacts"] = [ArtifactRecord(**item) for item in payload.get("artifacts", [])]
        unexpected = [key for key in payload if key not in _PRE_ROLLBACK_FIELDS]
        if unexpected:
            raise TypeError(
                "DeploymentManifest.__init__() got an unexpected keyword "
                f"argument '{unexpected[0]}'"
            )
        return DeploymentManifest(**payload)

    downgraded = _previous_reader(json.loads(text))
    assert downgraded.profile == "default"
    assert downgraded.port == 8787

    # Populated settings still come back through the sidecar.
    loaded = load_manifest("default")
    assert loaded is not None
    assert loaded.provider_options == {
        "opencode": {
            "apiKey": "sk-stored",
            "_upstream": "https://api.deepseek.com/v1",
            "_upstream_v": 2,
        }
    }


def test_provider_options_sidecar_is_cleared_with_the_store(monkeypatch, tmp_path: Path) -> None:
    """An emptied store must not leave a sidecar the next load resurrects."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _manifest()
    manifest.provider_options = {"opencode": {"apiKey": "sk-stored"}}
    save_manifest(manifest)
    sidecar = manifest_path("default").with_name("manifest.json.provider-options.json")
    assert sidecar.exists()

    manifest.provider_options = {}
    save_manifest(manifest)

    assert not sidecar.exists()
    loaded = load_manifest("default")
    assert loaded is not None
    assert loaded.provider_options == {}


def test_failed_option_store_write_publishes_nothing(
    monkeypatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed sidecar write must not leave the new manifest paired with old options.

    Deactivation captures the live credential, strips it from the tool config,
    then saves the stopped profile. If the option store cannot be written, the
    manifest write must not land either: the profile on disk then keeps the
    mutations and options it was saved with -- a consistent, still-working
    deployment -- instead of a stopped manifest whose key is gone.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _manifest()
    manifest.provider_options = {"opencode": {"apiKey": "sk-before", "_upstream_v": 2}}
    manifest.mutations = [ManagedMutation(target="opencode", kind="json-block", path=str(tmp_path))]
    save_manifest(manifest)

    stopped = _manifest()
    stopped.provider_options = {"opencode": {"apiKey": "sk-after", "_upstream_v": 2}}
    stopped.mutations = []

    real_stage = state._stage_text
    sidecar = manifest_path("default").with_name("manifest.json.provider-options.json")

    def _exploding_stage(path: Path, data: str) -> Path:
        if Path(path) == sidecar:
            raise OSError("disk full")
        return real_stage(path, data)

    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(state, "_stage_text", _exploding_stage)
        save_manifest(stopped)

    assert any("Cannot save deployment manifest" in record.message for record in caplog.records)
    loaded = load_manifest("default")
    assert loaded is not None
    # The pair on disk is the one that was saved together, not a mix.
    assert loaded.mutations
    assert loaded.provider_options == {"opencode": {"apiKey": "sk-before", "_upstream_v": 2}}
    # The first payload was already staged when the second failed. Its temp file
    # is not part of the pair, so leaving it behind was a leak: the caller saw
    # the save refused and the deployment directory kept a stray copy of the
    # manifest that had not been published.
    assert _stray_temp_files(manifest_path("default")) == []


def test_restore_recovery_manifest_restores_the_credential(monkeypatch, tmp_path: Path) -> None:
    """Manual recovery must restore the whole snapshot, provider options included.

    The snapshot's credential lives in a sidecar beside it, so copying only the
    manifest the failure message names restored a deployment with no
    ``provider_options`` and left OpenCode unauthenticated.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    original = _manifest()
    original.provider_options = {"opencode": {"apiKey": "sk-snapshot", "_upstream_v": 2}}
    original.mutations = [ManagedMutation(target="opencode", kind="json-block", path=str(tmp_path))]
    save_recovery_manifest(original)

    # The failed apply overwrote the active manifest and its store.
    broken = _manifest()
    broken.port = 9999
    broken.provider_options = {"opencode": {"apiKey": "sk-failed"}}
    save_manifest(broken)
    assert load_manifest("default").port == 9999

    assert restore_recovery_manifest("default") is True

    restored = load_manifest("default")
    assert restored is not None
    assert restored.port == 8787
    assert restored.provider_options == {"opencode": {"apiKey": "sk-snapshot", "_upstream_v": 2}}


def test_restore_recovery_manifest_clears_an_inherited_credential(
    monkeypatch, tmp_path: Path
) -> None:
    """A snapshot with no credential must not inherit the failed apply's key."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    save_recovery_manifest(_manifest())

    broken = _manifest()
    broken.provider_options = {"opencode": {"apiKey": "sk-failed"}}
    save_manifest(broken)

    assert restore_recovery_manifest("default") is True

    loaded = load_manifest("default")
    assert loaded is not None
    assert loaded.provider_options == {}


def test_failed_manifest_publish_keeps_the_previous_complete_pair(
    monkeypatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A save that cannot publish the manifest must not publish the store either.

    The pair is published store-first, so a failure after that point used to
    leave the new options beside the previous manifest -- the next load then
    reads a credential that belongs to a deployment the operator never had.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    before = _manifest()
    before.provider_options = {"opencode": {"apiKey": "sk-before", "_upstream_v": 2}}
    before.mutations = [ManagedMutation(target="opencode", kind="json-block", path=str(tmp_path))]
    save_manifest(before)

    after = _manifest()
    after.provider_options = {"opencode": {"apiKey": "sk-after", "_upstream_v": 2}}
    after.mutations = []

    real_replace = os.replace
    manifest_file = manifest_path("default")

    def replace(src, dst, *args, **kwargs):
        if Path(dst) == manifest_file:
            raise OSError("disk full")
        return real_replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(state.os, "replace", replace)
        save_manifest(after)

    assert any("Cannot save deployment manifest" in record.message for record in caplog.records)
    loaded = load_manifest("default")
    assert loaded is not None
    assert loaded.mutations
    assert loaded.provider_options == {"opencode": {"apiKey": "sk-before", "_upstream_v": 2}}


def test_restore_recovery_manifest_keeps_the_active_pair_on_a_failed_publish(
    monkeypatch, tmp_path: Path
) -> None:
    """A recovery that cannot publish the manifest must restore the active store.

    The snapshot's store is published first, so an interrupted restore used to
    pair the live manifest with the snapshot's options and report success.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    active = _manifest()
    active.provider_options = {"opencode": {"apiKey": "sk-live", "_upstream_v": 2}}
    active.mutations = [ManagedMutation(target="opencode", kind="json-block", path=str(tmp_path))]
    save_manifest(active)

    snapshot = _manifest()
    snapshot.provider_options = {"opencode": {"apiKey": "sk-snapshot", "_upstream_v": 2}}
    save_recovery_manifest(snapshot)

    real_replace = os.replace
    manifest_file = manifest_path("default")

    def replace(src, dst, *args, **kwargs):
        if Path(dst) == manifest_file:
            raise OSError("disk full")
        return real_replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(state.os, "replace", replace)
        with pytest.raises(OSError, match="disk full"):
            restore_recovery_manifest("default")

    loaded = load_manifest("default")
    assert loaded is not None
    assert loaded.mutations
    assert loaded.provider_options == {"opencode": {"apiKey": "sk-live", "_upstream_v": 2}}

    # The snapshot survives the failed attempt and still restores cleanly.
    assert restore_recovery_manifest("default") is True
    restored = load_manifest("default")
    assert restored is not None
    assert restored.provider_options == {"opencode": {"apiKey": "sk-snapshot", "_upstream_v": 2}}


def test_failed_rollback_retains_the_previous_store_bytes(monkeypatch, tmp_path: Path) -> None:
    """A publish that fails AND cannot roll back must not lose the old store.

    Publication replaces the sidecar before the manifest, so the rollback is
    another write. When that write fails too -- the disk is still full -- the
    previous store used to exist only in memory, and the process exiting left a
    new store beside the old manifest with nothing to restore from. Retaining
    the bytes before the replace means the previous pair is still recoverable
    from disk.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    before = _manifest()
    before.provider_options = {"opencode": {"apiKey": "sk-before", "_upstream_v": 2}}
    before.mutations = [ManagedMutation(target="opencode", kind="json-block", path=str(tmp_path))]
    save_manifest(before)

    after = _manifest()
    after.provider_options = {"opencode": {"apiKey": "sk-after", "_upstream_v": 2}}
    after.mutations = []

    manifest_file = manifest_path("default")
    options_file = state._provider_options_path(manifest_file)
    # Spelled out rather than imported from the module under test: a missing
    # helper would make this test red for the wrong reason.
    retained_file = options_file.with_name(options_file.name + ".previous")
    real_replace = os.replace
    publishing_failed = False

    def replace(src, dst, *args, **kwargs):
        nonlocal publishing_failed
        # The manifest publish fails because the disk is full, and it is still
        # full when the rollback tries to put the previous store back -- the case
        # where a rollback that is itself a write has nothing left to restore.
        if Path(dst) == manifest_file:
            publishing_failed = True
            raise OSError("disk full")
        if publishing_failed:
            raise OSError("disk full")
        return real_replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as patched, pytest.raises(OSError, match="retained at"):
        patched.setattr(state.os, "replace", replace)
        # Strict, so the retention message surfaces: the non-strict path logs a
        # warning and continues, which is the caller behaviour around a stop.
        state.save_manifest_strict(after)

    assert load_manifest("default").mutations
    # The previous store survives at its retained path, byte for byte, and is
    # what an operator or a recovery can put back.
    assert json.loads(retained_file.read_text(encoding="utf-8")) == {
        "opencode": {"apiKey": "sk-before", "_upstream_v": 2}
    }
    assert _stray_temp_files(manifest_file) == []


def test_a_retained_pair_survives_a_retry_that_fails_before_retention(
    monkeypatch, tmp_path: Path
) -> None:
    """A retry must not retire the copy an interrupted publication retained.

    The first attempt replaced the store, failed to publish the manifest and
    could not roll back, so ``.previous`` is now the only place the store the
    on-disk manifest belongs to still exists. A retry that fails while staging
    -- before it reaches retention -- used to unlink that copy in cleanup,
    leaving the new store beside the old manifest with nothing to restore from.
    A retry that does reach retention used to overwrite it with the same
    unpublished bytes.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    before = _manifest()
    before.provider_options = {"opencode": {"apiKey": "sk-before", "_upstream_v": 2}}
    before.mutations = [ManagedMutation(target="opencode", kind="json-block", path=str(tmp_path))]
    save_manifest(before)

    after = _manifest()
    after.provider_options = {"opencode": {"apiKey": "sk-after", "_upstream_v": 2}}
    after.mutations = []

    manifest_file = manifest_path("default")
    options_file = state._provider_options_path(manifest_file)
    retained_file = options_file.with_name(options_file.name + ".previous")
    real_replace = os.replace
    publishing_failed = False

    def replace_failing(src, dst, *args, **kwargs):
        nonlocal publishing_failed
        if Path(dst) == manifest_file:
            publishing_failed = True
            raise OSError("disk full")
        if publishing_failed:
            raise OSError("disk full")
        return real_replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as patched, pytest.raises(OSError, match="retained at"):
        patched.setattr(state.os, "replace", replace_failing)
        state.save_manifest_strict(after)
    assert json.loads(retained_file.read_text(encoding="utf-8")) == {
        "opencode": {"apiKey": "sk-before", "_upstream_v": 2}
    }

    # Retry: the sidecar cannot be staged at all this time.
    real_stage = state._stage_text

    def staging_fails(path: Path, data: str) -> Path:
        if Path(path) == options_file:
            raise OSError("disk full")
        return real_stage(path, data)

    with monkeypatch.context() as patched, pytest.raises(OSError, match="disk full"):
        patched.setattr(state, "_stage_text", staging_fails)
        state.save_manifest_strict(after)

    assert json.loads(retained_file.read_text(encoding="utf-8")) == {
        "opencode": {"apiKey": "sk-before", "_upstream_v": 2}
    }
    loaded = load_manifest("default")
    assert loaded is not None
    assert loaded.mutations
    assert _stray_temp_files(manifest_file) == []

    # And a retry that does reach retention keeps those bytes rather than
    # replacing them with the store the failed publish left behind.
    with monkeypatch.context() as patched, pytest.raises(OSError, match="retained at"):
        publishing_failed = False
        patched.setattr(state.os, "replace", replace_failing)
        state.save_manifest_strict(after)
    assert json.loads(retained_file.read_text(encoding="utf-8")) == {
        "opencode": {"apiKey": "sk-before", "_upstream_v": 2}
    }

    # The pair publishes on its own once storage recovers, and the copy goes.
    save_manifest(after)
    assert not retained_file.exists()
    recovered = load_manifest("default")
    assert recovered is not None
    assert recovered.provider_options == {"opencode": {"apiKey": "sk-after", "_upstream_v": 2}}
    assert recovered.mutations == []


def test_successful_publish_removes_the_retained_previous_store(
    monkeypatch, tmp_path: Path
) -> None:
    """Retention is per commit: a published pair leaves no rollback copy behind."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    before = _manifest()
    before.provider_options = {"opencode": {"apiKey": "sk-before", "_upstream_v": 2}}
    before.mutations = [ManagedMutation(target="opencode", kind="json-block", path=str(tmp_path))]
    save_manifest(before)

    after = _manifest()
    after.provider_options = {"opencode": {"apiKey": "sk-after", "_upstream_v": 2}}
    after.mutations = []
    save_manifest(after)

    manifest_file = manifest_path("default")
    options_file = state._provider_options_path(manifest_file)
    retained_file = options_file.with_name(options_file.name + ".previous")
    assert not retained_file.exists()
    assert _stray_temp_files(manifest_file) == []
    loaded = load_manifest("default")
    assert loaded is not None
    assert loaded.provider_options == {"opencode": {"apiKey": "sk-after", "_upstream_v": 2}}
    assert loaded.mutations == []


def test_restore_recovery_manifest_refuses_a_corrupt_snapshot(monkeypatch, tmp_path: Path) -> None:
    """A corrupt snapshot must not overwrite the active manifest."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    save_manifest(_manifest())
    recovery_manifest_path("default").write_text("{not json", encoding="utf-8")

    with pytest.raises(ManifestError):
        restore_recovery_manifest("default")

    loaded = load_manifest("default")
    assert loaded is not None
    assert loaded.profile == "default"


def test_restore_recovery_manifest_reports_a_missing_snapshot(monkeypatch, tmp_path: Path) -> None:
    """Nothing to restore is a False result, not an exception."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert restore_recovery_manifest("default") is False


def test_load_manifest_reads_a_profile_written_by_a_newer_cli(monkeypatch, tmp_path: Path) -> None:
    """A rollback must still read profiles that carry fields it does not know.

    ``provider_options`` arrived with the OpenCode model support; a CLI built
    before it deserialises every field in the file into its own constructor and
    raised ``TypeError: unexpected keyword argument 'provider_options'`` on
    profiles that never used OpenCode. Unknown fields are now dropped with a
    warning so the profile stays loadable.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    profile_dir = tmp_path / ".headroom" / "deploy" / "default"
    profile_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "profile": "default",
        "preset": "persistent-service",
        "runtime_kind": "python",
        "supervisor_kind": "service",
        "scope": "user",
        "provider_mode": "manual",
        "targets": ["claude"],
        "port": 8787,
        "host": "127.0.0.1",
        "backend": "anthropic",
        # Written by a newer CLI; this build has no such field in some cases and
        # must not fail on the ones it does not model.
        "provider_options": {"opencode": {"apiKey": "sk-newer"}},
        "some_future_field": {"nested": True},
    }
    (profile_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_manifest("default")

    assert loaded is not None
    assert loaded.profile == "default"
    assert loaded.port == 8787


def test_load_manifest_keeps_provider_options_it_models(monkeypatch, tmp_path: Path) -> None:
    """Unknown fields are dropped, modelled ones are loaded as written."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _manifest()
    manifest.provider_options = {"opencode": {"apiKey": "sk-stored"}}
    save_manifest(manifest)

    payload = json.loads((manifest_path("default")).read_text(encoding="utf-8"))
    payload["artifacts_v2"] = []
    manifest_path("default").write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_manifest("default")

    assert loaded is not None
    assert loaded.provider_options == {"opencode": {"apiKey": "sk-stored"}}
