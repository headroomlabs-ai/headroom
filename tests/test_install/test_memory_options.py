from __future__ import annotations

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from headroom.cli.main import main
from headroom.install.planner import build_manifest
from headroom.install.runtime import build_runtime_command, start_persistent_docker
from headroom.install.state import load_manifest, save_manifest


def test_learning_project_storage_round_trips_into_runtime(monkeypatch, tmp_path: Path) -> None:
    """A persistent profile must carry learning/project storage without patches."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HEADROOM_WORKSPACE_DIR", raising=False)

    manifest = build_manifest(
        profile="memory-project",
        preset="persistent-service",
        runtime_kind="python",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        backend="anthropic",
        anyllm_provider=None,
        region=None,
        proxy_mode=None,
        memory_enabled=True,
        learn_enabled=True,
        memory_storage_mode="project",
        traffic_learning_min_evidence=7,
        memory_project_root=str(tmp_path / "scratch-project"),
        telemetry_enabled=False,
        image="ghcr.io/headroomlabs-ai/headroom:latest",
    )
    save_manifest(manifest)

    loaded = load_manifest("memory-project")

    assert loaded is not None
    assert loaded.learn_enabled is True
    assert loaded.memory_storage_mode == "project"
    assert loaded.traffic_learning_min_evidence == 7
    assert loaded.memory_project_root == str(tmp_path / "scratch-project")
    command = build_runtime_command(loaded)
    assert command[command.index("proxy") + 1 :] == [
        "--host",
        "127.0.0.1",
        "--port",
        "8787",
        "--headroom-deployment-profile",
        "memory-project",
        "--headroom-deployment-runtime",
        "python",
        "--backend",
        "anthropic",
        "--no-telemetry",
        "--memory",
        "--memory-db-path",
        str(tmp_path / ".headroom" / "memory.db"),
        "--learn",
        "--memory-storage",
        "project",
        "--min-evidence",
        "7",
        "--memory-project-root",
        str(tmp_path / "scratch-project"),
    ]


def test_install_apply_persists_explicit_memory_options(monkeypatch, tmp_path: Path) -> None:
    captured = []
    monkeypatch.setattr("headroom.cli.install._apply_manifest", captured.append)

    result = CliRunner().invoke(
        main,
        [
            "install",
            "apply",
            "--learn",
            "--memory-storage",
            "user",
            "--min-evidence",
            "7",
            "--memory-project-root",
            str(tmp_path / "scratch-project"),
            "--mode",
            "cache",
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = captured[0]
    assert manifest.memory_enabled is True
    assert manifest.learn_enabled is True
    assert manifest.memory_storage_mode == "user"
    assert manifest.traffic_learning_min_evidence == 7
    assert manifest.memory_project_root == str(tmp_path / "scratch-project")
    assert manifest.proxy_args.count("--mode") == 1
    assert "HEADROOM_MODE" not in manifest.base_env


def test_install_apply_no_learn_is_persistent_override(monkeypatch) -> None:
    captured = []
    monkeypatch.setattr("headroom.cli.install._apply_manifest", captured.append)

    result = CliRunner().invoke(main, ["install", "apply", "--memory", "--no-learn"])

    assert result.exit_code == 0, result.output
    manifest = captured[0]
    assert manifest.memory_enabled is True
    assert manifest.learn_enabled is False
    assert "--no-learn" in manifest.proxy_args


@pytest.mark.parametrize("command", [["install", "apply"], ["deploy", "--no-docker"]])
@pytest.mark.parametrize("threshold", [None, 5, 7])
@pytest.mark.parametrize("saved_threshold", [None, 11])
def test_saved_threshold_reaches_proxy_unless_install_overrides_it(
    monkeypatch,
    tmp_path: Path,
    command: list[str],
    threshold: int | None,
    saved_threshold: int | None,
) -> None:
    from headroom import settings_store

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HEADROOM_SETTINGS_PATH", str(tmp_path / "settings.json"))
    settings_store.save({} if saved_threshold is None else {"min_evidence": saved_threshold})
    manifests = []
    configs = []
    monkeypatch.setattr("headroom.cli.install._apply_manifest", manifests.append)
    monkeypatch.setattr(
        "headroom.proxy.server.run_server", lambda config, **kwargs: configs.append(config)
    )
    monkeypatch.setattr(
        "headroom.cli.port_discovery.probe_headroom_proxy", lambda *args, **kwargs: False
    )
    args = [*command, "--learn", "--providers", "manual"]
    if threshold is not None:
        args.extend(["--min-evidence", str(threshold)])

    result = CliRunner().invoke(main, args)

    assert result.exit_code == 0, result.output
    save_manifest(manifests[0])
    loaded = load_manifest(manifests[0].profile)
    assert loaded is not None
    result = CliRunner().invoke(main, ["proxy", *loaded.proxy_args], env=loaded.base_env)
    assert result.exit_code == 0, result.output
    assert len(configs) == 1
    expected = threshold if threshold is not None else (saved_threshold or 5)
    assert configs[0].traffic_learning_min_evidence == expected
    assert loaded.traffic_learning_min_evidence == threshold


@pytest.mark.parametrize("env_threshold", ["11", ""])
def test_min_evidence_env_precedence(env_threshold: str) -> None:
    manifest = build_manifest(
        profile="memory-env-precedence",
        preset="persistent-service",
        runtime_kind="python",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        backend="anthropic",
        anyllm_provider=None,
        region=None,
        proxy_mode=None,
        memory_enabled=True,
        learn_enabled=True,
        memory_storage_mode="project",
        traffic_learning_min_evidence=7,
        memory_project_root="",
        telemetry_enabled=False,
        image="ghcr.io/headroomlabs-ai/headroom:latest",
        extra_env={"HEADROOM_MIN_EVIDENCE": env_threshold},
    )

    assert manifest.base_env["HEADROOM_MIN_EVIDENCE"] == env_threshold
    if env_threshold:
        assert "--min-evidence" not in manifest.proxy_args
    else:
        assert manifest.proxy_args[manifest.proxy_args.index("--min-evidence") + 1] == "7"


def test_docker_learning_options_omit_host_memory_path(tmp_path: Path) -> None:
    manifest = build_manifest(
        profile="memory-docker",
        preset="persistent-docker",
        runtime_kind="docker",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        backend="anthropic",
        anyllm_provider=None,
        region=None,
        proxy_mode=None,
        memory_enabled=True,
        learn_enabled=True,
        memory_storage_mode="project",
        traffic_learning_min_evidence=7,
        memory_project_root=str(tmp_path / "scratch-project"),
        telemetry_enabled=False,
        image="ghcr.io/headroomlabs-ai/headroom:latest",
    )

    assert "--memory" in manifest.proxy_args
    assert "--memory-db-path" not in manifest.proxy_args
    assert "--learn" in manifest.proxy_args
    assert manifest.proxy_args[-6:] == [
        "--memory-storage",
        "project",
        "--min-evidence",
        "7",
        "--memory-project-root",
        str(tmp_path / "scratch-project"),
    ]


@pytest.mark.parametrize("manifest_threshold", [None, "", "13"])
@pytest.mark.parametrize("settings_threshold", [None, 11])
@pytest.mark.parametrize("saved_threshold", [None, 7])
def test_docker_threshold_override_is_resolved_on_each_launch(
    monkeypatch,
    tmp_path: Path,
    manifest_threshold: str | None,
    settings_threshold: int | None,
    saved_threshold: int | None,
) -> None:
    from headroom import settings_store
    from headroom.cli.proxy import proxy

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = build_manifest(
        profile="docker-threshold",
        preset="persistent-docker",
        runtime_kind="docker",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        backend="anthropic",
        anyllm_provider=None,
        region=None,
        proxy_mode=None,
        memory_enabled=True,
        learn_enabled=True,
        traffic_learning_min_evidence=saved_threshold,
        telemetry_enabled=False,
        image="headroom:test-image",
        extra_env=(
            {} if manifest_threshold is None else {"HEADROOM_MIN_EVIDENCE": manifest_threshold}
        ),
    )
    save_manifest(manifest)
    saved_args = manifest.proxy_args.copy()

    invalid_thresholds = ["0", "-1", "invalid", " ", "1.5"]
    for host_threshold in [None, "", "11", " +0_11 ", "9" * 40, None, *invalid_thresholds]:
        monkeypatch.delenv("HEADROOM_MIN_EVIDENCE", raising=False)
        if host_threshold is not None:
            monkeypatch.setenv("HEADROOM_MIN_EVIDENCE", host_threshold)
        monkeypatch.setattr(settings_store, "_SEEDED_ENV", {})
        if settings_threshold is not None:
            settings_store.apply_to_environ({"min_evidence": settings_threshold})
        loaded = load_manifest(manifest.profile)
        assert loaded is not None
        override = host_threshold if manifest_threshold is None else manifest_threshold
        if override in invalid_thresholds:
            with monkeypatch.context() as no_docker:
                no_docker.setattr(
                    "headroom.install.runtime.run",
                    lambda *args, **kwargs: pytest.fail("Docker ran"),
                )
                no_docker.setattr(
                    "headroom.install.runtime.subprocess.run",
                    lambda *args, **kwargs: pytest.fail("Docker ran"),
                )
                with pytest.raises(ValueError, match="HEADROOM_MIN_EVIDENCE"):
                    start_persistent_docker(loaded)
            assert load_manifest(manifest.profile) == loaded
            assert loaded.proxy_args == saved_args
            continue
        command = build_runtime_command(loaded)
        args = command[command.index(manifest.image) + 1 :]
        forwarded = [command[i + 1] for i, value in enumerate(command) if value == "--env"]
        actual_env = None
        for value in forwarded:
            if value == "HEADROOM_MIN_EVIDENCE":
                actual_env = os.environ[value]
            elif value.startswith("HEADROOM_MIN_EVIDENCE="):
                actual_env = value.split("=", 1)[1]
        expected_env = str(settings_threshold) if settings_threshold is not None else None
        if host_threshold is not None:
            expected_env = host_threshold
        if manifest_threshold is not None:
            expected_env = manifest_threshold
        assert actual_env == expected_env
        with monkeypatch.context() as container_env:
            container_env.delenv("HEADROOM_MIN_EVIDENCE", raising=False)
            if actual_env is not None:
                container_env.setenv("HEADROOM_MIN_EVIDENCE", actual_env)
            with proxy.make_context("proxy", args.copy()) as context:
                expected = int(override) if override else saved_threshold
                parsed_default = int(actual_env) if actual_env else None
                assert context.params["min_evidence"] == (expected or parsed_default)
        assert ("--min-evidence" in args) is (saved_threshold is not None and not bool(override))
        assert loaded.traffic_learning_min_evidence == saved_threshold
        assert loaded.proxy_args == saved_args


@pytest.mark.parametrize("runtime_kind", ["python", "docker"])
@pytest.mark.parametrize("project_root", [".", "../other-project", "~/project"])
def test_project_root_is_resolved_before_supervisor_start(
    monkeypatch, tmp_path: Path, runtime_kind: str, project_root: str
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    install_dir = tmp_path / "install"
    install_dir.mkdir()
    monkeypatch.chdir(install_dir)
    expected_root = str(Path(project_root).expanduser().resolve())
    manifest = build_manifest(
        profile="relative-root",
        preset="persistent-service",
        runtime_kind=runtime_kind,
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        backend="anthropic",
        anyllm_provider=None,
        region=None,
        proxy_mode=None,
        memory_enabled=True,
        memory_project_root=project_root,
        telemetry_enabled=False,
        image="ghcr.io/headroomlabs-ai/headroom:latest",
    )
    save_manifest(manifest)
    monkeypatch.chdir(tmp_path)

    loaded = load_manifest("relative-root")

    assert loaded is not None
    assert loaded.memory_project_root == expected_root
    command = build_runtime_command(loaded)
    assert command[command.index("--memory-project-root") + 1] == expected_root
