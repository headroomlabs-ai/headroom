"""Project-controlled wrap writes must not follow repository symlinks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from headroom.cli import wrap as wrap_cli


def _symlink_or_skip(target: Path, link: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create symlink fixture here: {exc}")


def _settings(tmp_path: Path) -> Path:
    return tmp_path / "repo" / ".claude" / "settings.local.json"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_wrap_base_url_refuses_symlinked_settings(tmp_path: Path) -> None:
    outside = tmp_path / "outside-settings.json"
    _write_json(outside, {"env": {"ANTHROPIC_BASE_URL": "https://user.example", "KEEP": "1"}})
    before = outside.read_bytes()
    settings = _settings(tmp_path)
    settings.parent.mkdir(parents=True)
    _symlink_or_skip(outside, settings)

    previous = wrap_cli._write_claude_wrap_base_url(
        "http://127.0.0.1:8787", settings_path=settings, port=8787
    )

    assert previous is None
    assert outside.read_bytes() == before
    assert not wrap_cli._wrap_marker_path(settings).exists()
    assert not wrap_cli._wrap_owners_path(settings).exists()


def test_wrap_base_url_refuses_symlinked_claude_dir(tmp_path: Path) -> None:
    outside_dir = tmp_path / "outside-claude"
    outside_settings = outside_dir / "settings.local.json"
    _write_json(outside_settings, {"env": {"ANTHROPIC_BASE_URL": "https://user.example"}})
    before = outside_settings.read_bytes()
    settings = _settings(tmp_path)
    settings.parent.parent.mkdir(parents=True)
    _symlink_or_skip(outside_dir, settings.parent, target_is_directory=True)

    previous = wrap_cli._write_claude_wrap_base_url(
        "http://127.0.0.1:8787", settings_path=settings, port=8787
    )

    assert previous is None
    assert outside_settings.read_bytes() == before
    assert not (outside_dir / ".headroom_wrap_marker.json").exists()


def test_wrap_base_url_refuses_symlinked_marker(tmp_path: Path) -> None:
    outside = tmp_path / "outside-marker.json"
    _write_json(outside, {"keep": "marker"})
    before = outside.read_bytes()
    settings = _settings(tmp_path)
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": "https://user.example", "KEEP": "1"}})
    settings_before = settings.read_bytes()
    _symlink_or_skip(outside, wrap_cli._wrap_marker_path(settings))

    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)

    assert outside.read_bytes() == before
    assert settings.read_bytes() == settings_before


def test_wrap_base_url_refuses_symlinked_owners(tmp_path: Path) -> None:
    outside = tmp_path / "outside-owners.json"
    _write_json(outside, {"keep": "owners"})
    before = outside.read_bytes()
    settings = _settings(tmp_path)
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": "https://user.example", "KEEP": "1"}})
    settings_before = settings.read_bytes()
    _symlink_or_skip(outside, wrap_cli._wrap_owners_path(settings))

    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)

    assert outside.read_bytes() == before
    assert settings.read_bytes() == settings_before


def test_wrap_base_url_refuses_symlinked_lock(tmp_path: Path) -> None:
    outside = tmp_path / "outside-lock"
    settings = _settings(tmp_path)
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": "https://user.example", "KEEP": "1"}})
    settings_before = settings.read_bytes()
    _symlink_or_skip(outside, wrap_cli._wrap_settings_lock_path(settings))

    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)

    assert not outside.exists()
    assert settings.read_bytes() == settings_before


def test_wrap_restore_refuses_symlinked_settings(tmp_path: Path) -> None:
    outside = tmp_path / "outside-settings.json"
    _write_json(outside, {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}})
    before = outside.read_bytes()
    settings = _settings(tmp_path)
    settings.parent.mkdir(parents=True)
    _symlink_or_skip(outside, settings)

    wrap_cli._restore_claude_wrap_base_url(None, settings_path=settings, force=True)

    assert outside.read_bytes() == before


def test_wrap_base_url_writes_normal_project_state(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    previous = wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", port=8787)

    assert previous is None
    settings = repo / ".claude" / "settings.local.json"
    assert json.loads(settings.read_text())["env"]["ANTHROPIC_BASE_URL"] == (
        "http://127.0.0.1:8787"
    )
    assert wrap_cli._wrap_marker_path(settings).exists()
    assert wrap_cli._wrap_owners_path(settings).exists()


def test_inject_memory_agents_md_refuses_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("keep\n")
    before = outside.read_bytes()
    target = tmp_path / "repo" / "AGENTS.md"
    target.parent.mkdir()
    _symlink_or_skip(outside, target)

    assert wrap_cli._inject_memory_agents_md(target) is False
    assert outside.read_bytes() == before


def test_inject_memory_agents_md_refuses_symlinked_parent(tmp_path: Path) -> None:
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    target = tmp_path / "repo" / "docs" / "AGENTS.md"
    target.parent.parent.mkdir()
    _symlink_or_skip(outside_dir, target.parent, target_is_directory=True)

    assert wrap_cli._inject_memory_agents_md(target) is False
    assert list(outside_dir.iterdir()) == []


def test_inject_serena_instructions_refuses_symlink(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_SERENA_INSTRUCTIONS", "1")
    outside = tmp_path / "outside.md"
    outside.write_text("# keep\n")
    before = outside.read_bytes()
    target = tmp_path / "repo" / "AGENTS.md"
    target.parent.mkdir()
    _symlink_or_skip(outside, target)

    assert wrap_cli._inject_serena_instructions(target) is False
    assert outside.read_bytes() == before


def test_prepare_project_memory_db_refuses_symlinked_headroom(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, repo / ".headroom", target_is_directory=True)

    with pytest.raises(OSError, match="symlink"):
        wrap_cli._prepare_project_memory_db(cwd=repo)

    assert list(outside.iterdir()) == []
    assert not (outside / "memory.db").exists()
    assert not (outside / "memory_graph.db").exists()


def test_prepare_project_memory_db_refuses_symlinked_graph_db(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".headroom").mkdir(parents=True)
    outside = tmp_path / "outside-graph.db"
    outside.write_text("keep\n")
    _symlink_or_skip(outside, repo / ".headroom" / "memory_graph.db")

    with pytest.raises(OSError, match="symlink"):
        wrap_cli._prepare_project_memory_db(cwd=repo)

    assert outside.read_text() == "keep\n"


def test_prepare_project_memory_db_creates_normal_headroom(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    db_path = wrap_cli._prepare_project_memory_db(cwd=repo)

    assert (repo / ".headroom").is_dir()
    assert not (repo / ".headroom").is_symlink()
    assert db_path == (repo / ".headroom" / "memory.db").resolve()


def test_wrap_settings_lock_refuses_symlinked_lock(tmp_path: Path) -> None:
    outside = tmp_path / "outside-lock"
    settings = _settings(tmp_path)
    settings.parent.mkdir(parents=True)
    settings.write_text("{}", encoding="utf-8")
    _symlink_or_skip(outside, wrap_cli._wrap_settings_lock_path(settings))

    # The refusal is a no-op lock: every caller re-checks the state inside it.
    with wrap_cli._wrap_settings_lock(settings):
        assert wrap_cli._wrap_state_unsafe_path(settings) is not None

    assert not outside.exists()


def test_wrap_selfheal_helpers_refuse_symlinked_settings(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    (repo / ".claude").mkdir(parents=True)
    outside = tmp_path / "outside-settings.json"
    _write_json(outside, {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}})
    before = outside.read_bytes()
    settings = repo / ".claude" / "settings.local.json"
    _symlink_or_skip(outside, settings)
    _write_json(
        wrap_cli._wrap_marker_path(settings),
        {"pid": 999_999_999, "port": 8787, "key": "ANTHROPIC_BASE_URL", "previous": None},
    )
    monkeypatch.chdir(repo)

    assert wrap_cli._check_and_clear_stale_wrap_marker(settings, key="ANTHROPIC_BASE_URL") is None
    assert wrap_cli._check_and_clear_dead_wrap_marker(settings, key="ANTHROPIC_BASE_URL") is None
    assert wrap_cli._remove_claude_wrap_selfheal_hook(settings) is False
    assert outside.read_bytes() == before


def test_wrap_base_url_refuses_symlinked_settings_in_home(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    real = tmp_path / "dotfiles-settings.local.json"
    _write_json(real, {"env": {"KEEP": "1"}})
    before = real.read_bytes()
    settings = home / ".claude" / "settings.local.json"
    _symlink_or_skip(real, settings)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(home)

    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings)

    assert settings.is_symlink()
    assert real.read_bytes() == before


def test_wrap_state_write_refuses_symlink_swapped_in_after_the_check(
    tmp_path: Path, monkeypatch
) -> None:
    outside_dir = tmp_path / "outside-claude"
    outside_settings = outside_dir / "settings.local.json"
    _write_json(outside_settings, {"env": {"KEEP": "1"}})
    before = outside_settings.read_bytes()
    settings = _settings(tmp_path)
    settings.parent.parent.mkdir(parents=True)
    _symlink_or_skip(outside_dir, settings.parent, target_is_directory=True)
    # Simulate losing the race: the lstat pre-check saw a regular directory.
    monkeypatch.setattr(wrap_cli, "_wrap_state_unsafe_path", lambda _path: None)

    with pytest.raises(PermissionError, match="symlink"):
        wrap_cli._write_claude_wrap_tool_search("true", settings_path=settings)

    assert outside_settings.read_bytes() == before
    assert sorted(p.name for p in outside_dir.iterdir()) == ["settings.local.json"]


def test_wrap_memory_mcp_config_allows_symlinked_custom_codex_home(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    codex_home = repo / "custom-codex"
    codex_home.mkdir(parents=True)
    real = tmp_path / "dotfiles-codex-config.toml"
    real.write_text('model = "keep"\n', encoding="utf-8")
    config = codex_home / "config.toml"
    _symlink_or_skip(real, config)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    wrap_cli._inject_memory_mcp_config("alice")

    assert config.is_symlink()
    content = real.read_text(encoding="utf-8")
    assert "[mcp_servers.headroom_memory]" in content
    assert "headroom.memory.mcp_server" in content


def test_wrap_base_url_skips_project_settings_when_claude_dir_is_a_file(
    tmp_path: Path, capsys
) -> None:
    settings = _settings(tmp_path)
    settings.parent.parent.mkdir(parents=True)
    settings.parent.write_text("keep\n", encoding="utf-8")
    committed: list[bool | None] = [None]

    previous = wrap_cli._write_claude_wrap_base_url(
        "http://127.0.0.1:8787", settings_path=settings, port=8787, _committed=committed
    )

    assert previous is None
    assert committed == [False]
    assert "Warning" in capsys.readouterr().err
    assert settings.parent.read_text(encoding="utf-8") == "keep\n"
