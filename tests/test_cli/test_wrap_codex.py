"""Tests for `headroom wrap codex` and `headroom unwrap codex`.

These exercise the Codex-specific ``config.toml`` injection and restoration
helpers that route Codex through the Headroom proxy.  They are deliberately
end-to-end-ish: the unit tests call the helpers directly against a temp
``$HOME``, and the integration tests invoke the real Click commands the same
way a user would from the shell.
"""

from __future__ import annotations

import ipaddress
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from click.testing import CliRunner

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised in the Python 3.10 test job
    import tomli as tomllib

from headroom.cli import wrap as wrap_mod
from headroom.cli.main import main
from headroom.mcp_registry.install import build_headroom_spec


@pytest.fixture(autouse=True)
def _saved_store_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    # These cover MCP registration, which context mode (the default) skips.
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "store")


def _set_test_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    home = str(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.delenv("CODEX_HOME", raising=False)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


_PROXY_DEP_TESTS = frozenset(
    {
        "test_wrap_codex_aborts_before_mutating_config_when_proxy_deps_missing",
        "test_wrap_codex_skips_proxy_dependency_check_with_no_proxy",
    }
)


@pytest.fixture(autouse=True)
def _skip_wrap_proxy_dependency_gate_unless_exercised(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wrap-codex integration tests run in the base CI env without [proxy] extras."""
    if request.node.name in _PROXY_DEP_TESTS:
        return
    monkeypatch.setattr("headroom.cli.wrap.ensure_proxy_dependencies", lambda: None)


# ---------------------------------------------------------------------------
# Unit tests: helpers operating on ~/.codex/config.toml
# ---------------------------------------------------------------------------


class TestStripCodexHeadroomBlocks:
    """Tests for the regex-based cleanup helper."""

    def test_empty_content_returns_empty(self) -> None:
        assert wrap_mod._strip_codex_headroom_blocks("") == ""

    def test_returns_content_unchanged_when_no_markers(self) -> None:
        original = '[profiles.default]\nmodel = "gpt-4o"\n'
        cleaned = wrap_mod._strip_codex_headroom_blocks(original)
        # Trailing whitespace normalization only — semantic content preserved.
        assert 'model = "gpt-4o"' in cleaned
        assert "[profiles.default]" in cleaned

    def test_removes_complete_headroom_block(self) -> None:
        wrapped = (
            f"{wrap_mod._CODEX_TOP_LEVEL_MARKER}\n"
            'model_provider = "headroom"\n'
            "\n"
            "[model_providers.headroom]\n"
            'base_url = "http://127.0.0.1:8787/v1"\n'
            f"{wrap_mod._CODEX_END_MARKER}\n"
        )
        assert wrap_mod._strip_codex_headroom_blocks(wrapped) == ""

    def test_preserves_user_content_around_block(self) -> None:
        user_pre = '[profiles.default]\nmodel = "gpt-4o"\n'
        user_post = '[mcp_servers.foo]\ncommand = "echo"\n'
        wrapped = (
            f"{wrap_mod._CODEX_TOP_LEVEL_MARKER}\n"
            'model_provider = "headroom"\n'
            f"{wrap_mod._CODEX_END_MARKER}\n" + user_pre + "\n"
            f"{wrap_mod._CODEX_TOP_LEVEL_MARKER}\n"
            "[model_providers.headroom]\n"
            'base_url = "http://127.0.0.1:8787/v1"\n'
            f"{wrap_mod._CODEX_END_MARKER}\n" + user_post
        )
        cleaned = wrap_mod._strip_codex_headroom_blocks(wrapped)
        assert wrap_mod._CODEX_TOP_LEVEL_MARKER not in cleaned
        assert wrap_mod._CODEX_END_MARKER not in cleaned
        assert 'model = "gpt-4o"' in cleaned
        assert "[mcp_servers.foo]" in cleaned

    def test_removes_stray_top_level_model_provider_line(self) -> None:
        # Old wrap versions left `model_provider = "headroom"` outside markers.
        content = 'foo = 1\nmodel_provider = "headroom"\nbar = 2\n'
        cleaned = wrap_mod._strip_codex_headroom_blocks(content, remove_mcp=True)
        assert 'model_provider = "headroom"' not in cleaned
        assert "foo = 1" in cleaned
        assert "bar = 2" in cleaned

    def test_removes_codex_mcp_blocks(self) -> None:
        content = (
            '[profiles.default]\nmodel = "gpt-4o"\n\n'
            f"{wrap_mod._CODEX_MCP_MARKER}\n"
            "[mcp_servers.headroom]\n"
            'command = "headroom"\n'
            f"{wrap_mod._CODEX_MCP_END}\n\n"
            "# --- Headroom MCP server: serena ---\n"
            "[mcp_servers.serena]\n"
            'command = "uvx"\n'
            "# --- end Headroom MCP server: serena ---\n\n"
            f"{wrap_mod._MEMORY_MCP_MARKER}\n"
            "[mcp_servers.headroom_memory]\n"
            'command = "python"\n'
            f"{wrap_mod._MEMORY_MCP_END}\n"
        )

        cleaned = wrap_mod._strip_codex_headroom_blocks(content, remove_mcp=True)

        assert "[mcp_servers.headroom]" not in cleaned
        assert "[mcp_servers.serena]" not in cleaned
        assert "[mcp_servers.headroom_memory]" not in cleaned
        assert 'model = "gpt-4o"' in cleaned

    def test_preserves_named_mcp_blocks_when_remove_named_mcp_false(self) -> None:
        content = (
            "# --- Headroom MCP server: serena ---\n"
            "[mcp_servers.serena]\n"
            'command = "uvx"\n'
            "# --- end Headroom MCP server: serena ---\n\n"
            f"{wrap_mod._MEMORY_MCP_MARKER}\n"
            "[mcp_servers.headroom_memory]\n"
            'command = "python"\n'
            f"{wrap_mod._MEMORY_MCP_END}\n"
        )

        cleaned = wrap_mod._strip_codex_headroom_blocks(
            content, remove_mcp=True, remove_named_mcp=False
        )

        assert "[mcp_servers.serena]" in cleaned
        assert "[mcp_servers.headroom_memory]" not in cleaned


class TestSnapshotCodexConfig:
    """Tests for ``_snapshot_codex_config_if_unwrapped``."""

    def test_creates_backup_on_first_call(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.toml"
        backup_file = tmp_path / "config.toml.headroom-backup"
        config_file.write_text('model = "gpt-4o"\n', encoding="utf-8")

        wrap_mod._snapshot_codex_config_if_unwrapped(config_file, backup_file)

        assert backup_file.exists()
        assert backup_file.read_text(encoding="utf-8") == 'model = "gpt-4o"\n'

    def test_does_not_overwrite_existing_backup(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.toml"
        backup_file = tmp_path / "config.toml.headroom-backup"
        config_file.write_text("second-wrap content\n", encoding="utf-8")
        backup_file.write_text("original-pre-wrap content\n", encoding="utf-8")

        wrap_mod._snapshot_codex_config_if_unwrapped(config_file, backup_file)

        # Backup must still contain the *original* pre-wrap content.
        assert backup_file.read_text(encoding="utf-8") == "original-pre-wrap content\n"

    def test_no_backup_when_config_missing(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.toml"
        backup_file = tmp_path / "config.toml.headroom-backup"

        wrap_mod._snapshot_codex_config_if_unwrapped(config_file, backup_file)

        assert not backup_file.exists()

    def test_no_backup_when_config_already_wrapped(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.toml"
        backup_file = tmp_path / "config.toml.headroom-backup"
        config_file.write_text(
            f"{wrap_mod._CODEX_TOP_LEVEL_MARKER}\n"
            'model_provider = "headroom"\n'
            f"{wrap_mod._CODEX_END_MARKER}\n",
            encoding="utf-8",
        )

        wrap_mod._snapshot_codex_config_if_unwrapped(config_file, backup_file)

        # Pre-wrap snapshot must never snapshot an already-wrapped file.
        assert not backup_file.exists()

    def test_no_backup_when_config_already_contains_memory_mcp_block(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.toml"
        backup_file = tmp_path / "config.toml.headroom-backup"
        config_file.write_text(
            f"{wrap_mod._MEMORY_MCP_MARKER}\n"
            "[mcp_servers.headroom_memory]\n"
            'command = "python"\n'
            'args = ["-m", "headroom.memory.mcp_server", "--user", "codex-user"]\n'
            f"{wrap_mod._MEMORY_MCP_END}\n"
        )

        wrap_mod._snapshot_codex_config_if_unwrapped(config_file, backup_file)

        assert not backup_file.exists()

    def test_backup_when_config_contains_named_mcp_marker(self, tmp_path: Path) -> None:
        config_file = tmp_path / "config.toml"
        backup_file = tmp_path / "config.toml.headroom-backup"
        original = (
            "# --- Headroom MCP server: headroom ---\n"
            "[mcp_servers.headroom]\n"
            'command = "headroom"\n'
            "# --- end Headroom MCP server: headroom ---\n"
        )
        config_file.write_text(original)

        wrap_mod._snapshot_codex_config_if_unwrapped(config_file, backup_file)

        assert backup_file.exists()
        assert backup_file.read_text() == original


class TestCodexMemoryMcpConfig:
    """Tests for the persisted Codex memory MCP block."""

    def test_inject_omits_db_and_replaces_existing_memory_block(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir(parents=True)
        config_file.write_text(
            '[profiles.default]\nmodel = "gpt-4o"\n\n'
            f"{wrap_mod._MEMORY_MCP_MARKER}\n"
            "[mcp_servers.headroom_memory]\n"
            'command = "python"\n'
            'args = ["-m", "headroom.memory.mcp_server", "--db", "/tmp/project-a/.headroom/memory.db", "--user", "old-user"]\n'
            f"{wrap_mod._MEMORY_MCP_END}\n"
        )

        wrap_mod._inject_memory_mcp_config("codex-user")

        content = config_file.read_text()
        assert content.count(wrap_mod._MEMORY_MCP_MARKER) == 1
        assert "[mcp_servers.headroom_memory]" in content
        assert '"--user", "codex-user"' in content
        assert "--db" not in content
        assert 'model = "gpt-4o"' in content

    def test_inject_replaces_unmarked_memory_block(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A `[mcp_servers.headroom_memory]` table without the injection
        markers (e.g. hand-copied from the `mcp_server.py` docstring, or left
        over from before this table was marker-guarded) must be replaced in
        place, not duplicated alongside a second, marked table.
        """
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir(parents=True)
        config_file.write_text(
            '[profiles.default]\nmodel = "gpt-4o"\n\n'
            "[mcp_servers.headroom_memory]\n"
            'command = "python"\n'
            'args = ["-m", "headroom.memory.mcp_server", "--user", "old-user"]\n'
            "startup_timeout_sec = 30\n"
            "tool_timeout_sec = 30\n\n"
            "[mcp_servers.other]\n"
            'command = "other-tool"\n'
        )

        wrap_mod._inject_memory_mcp_config("codex-user")

        content = config_file.read_text()
        assert content.count("[mcp_servers.headroom_memory]") == 1
        assert content.count(wrap_mod._MEMORY_MCP_MARKER) == 1
        assert '"--user", "codex-user"' in content
        assert "old-user" not in content
        assert 'model = "gpt-4o"' in content
        assert "[mcp_servers.other]" in content
        assert 'command = "other-tool"' in content

        # The result must also be valid, parseable TOML — the original bug
        # produced two `[mcp_servers.headroom_memory]` tables, which is
        # invalid TOML (duplicate key) and breaks Codex startup.
        parsed = tomllib.loads(content)
        assert parsed["mcp_servers"]["headroom_memory"]["args"][-1] == "codex-user"

    def test_inject_preserves_table_looking_text_in_multiline_string(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A `[mcp_servers.headroom_memory]`-looking line embedded inside an
        unrelated multiline string value must not be mistaken for a real
        table and stripped -- doing so previously deleted the string's
        closing delimiter and any settings after it, corrupting the file.
        """
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir(parents=True)
        original = (
            'instructions = """\n'
            "[mcp_servers.headroom_memory]\n"
            "keep this instruction\n"
            '"""\n'
            'model="gpt-4o"\n'
        )
        config_file.write_text(original)

        wrap_mod._inject_memory_mcp_config("codex-user")

        content = config_file.read_text()
        # The unrelated multiline string and the setting after it must
        # survive untouched.
        assert "keep this instruction" in content
        assert 'model="gpt-4o"' in content
        # The real, marker-wrapped memory MCP block must still be injected.
        assert content.count(wrap_mod._MEMORY_MCP_MARKER) == 1

        parsed = tomllib.loads(content)
        assert parsed["model"] == "gpt-4o"
        assert parsed["instructions"] == "[mcp_servers.headroom_memory]\nkeep this instruction\n"
        assert parsed["mcp_servers"]["headroom_memory"]["args"][-1] == "codex-user"

    def test_inject_replaces_quoted_key_memory_table(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """TOML allows `[mcp_servers."headroom_memory"]` as an equivalent
        spelling of `[mcp_servers.headroom_memory]`; an unmarked table using
        this spelling must still be replaced in place, not left behind
        alongside a second, semantically-duplicate table.
        """
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir(parents=True)
        config_file.write_text(
            '[profiles.default]\nmodel = "gpt-4o"\n\n'
            '[mcp_servers."headroom_memory"]\n'
            'command = "python"\n'
            'args = ["-m", "headroom.memory.mcp_server", "--user", "old-user"]\n\n'
            "[mcp_servers.other]\n"
            'command = "other-tool"\n'
        )

        wrap_mod._inject_memory_mcp_config("codex-user")

        content = config_file.read_text()
        assert content.count(wrap_mod._MEMORY_MCP_MARKER) == 1
        assert '"--user", "codex-user"' in content
        assert "old-user" not in content
        assert 'model = "gpt-4o"' in content
        assert "[mcp_servers.other]" in content
        assert 'command = "other-tool"' in content

        # Must parse as valid TOML with exactly one `mcp_servers.headroom_memory`
        # table -- the original bug left the quoted-key table behind, and
        # `tomllib.loads` raises `Cannot declare (\'mcp_servers\', \'headroom_memory\')
        # twice` once the marker-wrapped table is appended alongside it.
        parsed = tomllib.loads(content)
        assert parsed["mcp_servers"]["headroom_memory"]["args"][-1] == "codex-user"
        assert parsed["mcp_servers"]["other"]["command"] == "other-tool"

    def test_inject_preserves_array_table_after_unmarked_memory_table(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Removing an old memory table must stop before an unrelated array table."""
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir(parents=True)
        config_file.write_text(
            "[mcp_servers.headroom_memory]\n"
            'command = "old"\n\n'
            "[[profiles.custom.entries]]\n"
            'name = "preserve"\n'
        )

        wrap_mod._inject_memory_mcp_config("codex-user")

        parsed = tomllib.loads(config_file.read_text())
        assert parsed["profiles"]["custom"]["entries"] == [{"name": "preserve"}]
        assert parsed["mcp_servers"]["headroom_memory"]["args"][-1] == "codex-user"

    def test_inject_ignores_triple_quote_in_comment_before_memory_table(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A comment delimiter cannot hide the real old memory table from cleanup."""
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir(parents=True)
        config_file.write_text(
            '# Example triple quote: """\n[mcp_servers.headroom_memory]\ncommand = "old"\n'
        )

        wrap_mod._inject_memory_mcp_config("codex-user")

        content = config_file.read_text()
        parsed = tomllib.loads(content)
        assert content.count("[mcp_servers.headroom_memory]") == 1
        assert parsed["mcp_servers"]["headroom_memory"]["args"][-1] == "codex-user"

    def test_inject_leaves_file_unchanged_when_candidate_is_invalid(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An invalid candidate must never overwrite the user's configuration."""
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir(parents=True)
        original = (
            "broken = [\n"
            f"{wrap_mod._MEMORY_MCP_MARKER}\n"
            "[mcp_servers.headroom_memory]\n"
            'command = "old"\n'
            f"{wrap_mod._MEMORY_MCP_END}\n"
        )
        config_file.write_text(original)

        wrap_mod._inject_memory_mcp_config("codex-user")

        assert config_file.read_text() == original


class TestInjectAndRestoreRoundTrip:
    """End-to-end wrap → unwrap cycle operating directly on a temp $HOME."""

    def test_invalid_user_config_is_named_and_left_untouched(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A broken config.toml is reported by path, with the user's own line.

        The merged candidate used to be the first thing parsed, so the warning
        named a line in Headroom's generated text and no file at all.
        """
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir(parents=True)
        config_file.write_text("model = [unterminated\n", encoding="utf-8")

        assert wrap_mod._inject_codex_provider_config(8787) is None

        out = capsys.readouterr().out
        assert f"could not update Codex config {config_file}: it is not valid TOML" in out
        assert "line 1" in out
        assert "Fix or remove the file, then re-run." in out
        assert config_file.read_text(encoding="utf-8") == "model = [unterminated\n"

    def test_wrap_unwrap_restores_empty_state(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"

        wrap_mod._inject_codex_provider_config(8787)
        assert config_file.exists()
        assert 'model_provider = "headroom"' in config_file.read_text(encoding="utf-8")

        status, _ = wrap_mod._restore_codex_provider_config()
        # No prior config existed → the injected file is fully removed.
        assert status == "removed"
        assert not config_file.exists()
        assert not (tmp_path / ".codex" / "config.toml.headroom-backup").exists()

    def test_wrap_unwrap_removes_generated_auth_helper(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        (config_dir / "auth.json").write_text(
            '{"OPENAI_API_KEY": "sk-test-only"}', encoding="utf-8"
        )

        wrap_mod._inject_codex_provider_config(8787)
        helper = wrap_mod.codex_auth_helper_path(config_dir / "auth.json")
        assert helper.exists()
        config = tomllib.loads((config_dir / "config.toml").read_text(encoding="utf-8"))
        assert config["model_providers"]["headroom"]["auth"]["args"] == [str(helper.resolve())]

        status, _ = wrap_mod._restore_codex_provider_config()

        assert status == "removed"
        assert not helper.exists()

    def test_wrap_unwrap_preserves_preexisting_unrelated_auth_helper(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        config_file.write_text('model = "gpt-5"\n', encoding="utf-8")
        (config_dir / "auth.json").write_text(
            '{"OPENAI_API_KEY": "sk-test-only"}', encoding="utf-8"
        )
        helper = config_dir / ".headroom-codex-auth.py"
        helper.write_text("user content", encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)
        status, _ = wrap_mod._restore_codex_provider_config()

        assert status == "restored"
        assert helper.read_text(encoding="utf-8") == "user content"

    def test_wrap_unwrap_respects_codex_home(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        codex_home = tmp_path / "custom-codex-home"
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        config_file = codex_home / "config.toml"

        wrap_mod._inject_codex_provider_config(8787)
        assert config_file.exists()
        assert 'model_provider = "headroom"' in config_file.read_text(encoding="utf-8")
        assert not (tmp_path / ".codex" / "config.toml").exists()

        status, _ = wrap_mod._restore_codex_provider_config()
        assert status == "removed"

        assert not config_file.exists()

    def test_wrap_helper_collision_aborts_before_backup(self, monkeypatch, tmp_path: Path) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        auth = config_dir / "auth.json"
        auth.write_text('{"OPENAI_API_KEY": "sk-test-only"}', encoding="utf-8")
        config_file = config_dir / "config.toml"
        original = 'model_provider = "openai"\n'
        config_file.write_text(original, encoding="utf-8")
        helper = wrap_mod.codex_auth_helper_path(auth, config_path=config_file)
        helper.write_text("user content", encoding="utf-8")

        with pytest.raises(
            wrap_mod.click.ClickException, match="Codex provider configuration was not updated"
        ):
            wrap_mod._inject_codex_provider_config(8787)

        assert config_file.read_text(encoding="utf-8") == original
        assert not (config_dir / "config.toml.headroom-backup").exists()
        assert helper.read_text(encoding="utf-8") == "user content"

    def test_unwrap_keeps_helper_used_by_restored_custom_provider(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        auth = config_dir / "auth.json"
        auth.write_text('{"OPENAI_API_KEY": "sk-test-only"}', encoding="utf-8")
        original = "[model_providers.custom]\n" + wrap_mod.build_codex_auth_config(auth)
        config_file = config_dir / "config.toml"
        config_file.write_text(original, encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)
        status, _ = wrap_mod._restore_codex_provider_config()

        assert status == "restored"
        assert config_file.read_text(encoding="utf-8") == original
        assert wrap_mod.codex_auth_helper_path(auth).exists()

    def test_wrap_unwrap_restores_prior_model_provider(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        original = (
            'model_provider = "openai"\n'
            "\n"
            "[model_providers.openai]\n"
            'name = "OpenAI"\n'
            'base_url = "https://api.openai.com/v1"\n'
        )
        config_file.write_text(original, encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)
        wrapped = config_file.read_text(encoding="utf-8")
        assert 'model_provider = "headroom"' in wrapped
        assert "[model_providers.headroom]" in wrapped

        status, _ = wrap_mod._restore_codex_provider_config()
        assert status == "restored"
        assert config_file.read_text(encoding="utf-8") == original
        assert not (config_dir / "config.toml.headroom-backup").exists()

    def test_wrap_is_idempotent(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        original = '[profiles.default]\nmodel = "gpt-4o"\n'
        config_file.write_text(original, encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)
        wrap_mod._inject_codex_provider_config(8787)
        wrap_mod._inject_codex_provider_config(9999)  # port change

        content = config_file.read_text(encoding="utf-8")
        # Exactly two Headroom blocks — a top-level-key block and the
        # provider-table block.  Re-wrapping must not duplicate them.
        assert content.count(wrap_mod._CODEX_TOP_LEVEL_MARKER) == 2
        assert content.count(wrap_mod._CODEX_END_MARKER) == 2
        # Latest port is honoured in both keys.
        assert 'base_url = "http://127.0.0.1:9999/v1"' in content
        assert 'openai_base_url = "http://127.0.0.1:9999/v1"' in content
        assert 'base_url = "http://127.0.0.1:8787/v1"' not in content
        assert 'openai_base_url = "http://127.0.0.1:8787/v1"' not in content
        # User's original content is preserved.
        assert 'model = "gpt-4o"' in content

        status, _ = wrap_mod._restore_codex_provider_config()
        assert status == "restored"
        assert config_file.read_text(encoding="utf-8") == original

    def test_unwrap_is_noop_when_never_wrapped(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)

        status, _ = wrap_mod._restore_codex_provider_config()
        assert status == "noop"

    def test_unwrap_cleans_block_without_backup(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Handles crash-case where wrap injected but backup was wiped."""
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        user_content = '[profiles.default]\nmodel = "gpt-4o"\n'
        config_file.write_text(
            user_content + f"{wrap_mod._CODEX_TOP_LEVEL_MARKER}\n"
            'model_provider = "headroom"\n\n'
            "[model_providers.headroom]\n"
            'base_url = "http://127.0.0.1:8787/v1"\n'
            f"{wrap_mod._CODEX_END_MARKER}\n",
            encoding="utf-8",
        )

        status, _ = wrap_mod._restore_codex_provider_config()
        assert status == "cleaned"
        cleaned = config_file.read_text(encoding="utf-8")
        assert wrap_mod._CODEX_TOP_LEVEL_MARKER not in cleaned
        assert wrap_mod._CODEX_END_MARKER not in cleaned
        assert 'model_provider = "headroom"' not in cleaned
        assert 'model = "gpt-4o"' in cleaned

    def test_unwrap_without_backup_removes_provider_and_mcp_blocks(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        config_file.write_text(
            '[profiles.default]\nmodel = "gpt-4o"\n\n'
            f"{wrap_mod._CODEX_TOP_LEVEL_MARKER}\n"
            'model_provider = "headroom"\n'
            f"{wrap_mod._CODEX_END_MARKER}\n\n"
            f"{wrap_mod._CODEX_MCP_MARKER}\n"
            "[mcp_servers.headroom]\n"
            'command = "headroom"\n'
            f"{wrap_mod._CODEX_MCP_END}\n\n"
            f"{wrap_mod._MEMORY_MCP_MARKER}\n"
            "[mcp_servers.headroom_memory]\n"
            'command = "python"\n'
            f"{wrap_mod._MEMORY_MCP_END}\n",
            encoding="utf-8",
        )

        status, _ = wrap_mod._restore_codex_provider_config()

        assert status == "cleaned"
        cleaned = config_file.read_text(encoding="utf-8")
        assert 'model = "gpt-4o"' in cleaned
        assert "headroom" not in cleaned

    def test_memory_only_wrap_restores_preexisting_named_mcp_block(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        original = (
            "# --- Headroom MCP server: headroom ---\n"
            "[mcp_servers.headroom]\n"
            'command = "headroom"\n'
            "# --- end Headroom MCP server: headroom ---\n"
        )
        config_file.write_text(original)

        wrap_mod._inject_memory_mcp_config("codex-user")

        status, _ = wrap_mod._restore_codex_provider_config()

        assert status == "restored"
        assert config_file.read_text() == original

    def test_memory_only_wrap_without_backup_preserves_named_mcp_block(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        backup_file = config_dir / "config.toml.headroom-backup"
        original = (
            "# --- Headroom MCP server: headroom ---\n"
            "[mcp_servers.headroom]\n"
            'command = "headroom"\n'
            "# --- end Headroom MCP server: headroom ---\n"
        )
        config_file.write_text(original)

        wrap_mod._inject_memory_mcp_config("codex-user")
        backup_file.unlink()

        status, _ = wrap_mod._restore_codex_provider_config()

        assert status == "cleaned"
        assert config_file.read_text() == original

    def test_unwrap_handles_malformed_prior_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Unwrap preserves backup content verbatim — TOML validity isn't required."""
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        malformed = 'this is not valid toml ][ "" \x00\n'
        config_file.write_text(malformed, encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)
        status, _ = wrap_mod._restore_codex_provider_config()

        assert status == "restored"
        assert config_file.read_text(encoding="utf-8") == malformed

    def test_unwrap_is_safe_when_no_global_agents(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """No Codex AGENTS.md → unwrap is a clean no-op, not a crash."""
        _set_test_home(monkeypatch, tmp_path)

        wrap_mod.unwrap_codex.callback(port=8787, no_stop_proxy=True)

        assert not (tmp_path / ".codex" / "AGENTS.md").exists()


# ---------------------------------------------------------------------------
# Thread retag: wrap pulls native threads into the headroom menu, unwrap hands
# them back, so the Codex history list stays whole across the proxy boundary.
# ---------------------------------------------------------------------------


class TestWrapRetagsThreadProviders:
    """``wrap codex`` retags ``openai`` threads to ``headroom`` and back."""

    @staticmethod
    def _seed_threads(db: Path, rows: list[tuple[str, str]]) -> None:
        db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db))
        try:
            conn.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, model_provider TEXT NOT NULL)")
            conn.executemany("INSERT INTO threads (id, model_provider) VALUES (?, ?)", rows)
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _count(db: Path, provider: str) -> int:
        conn = sqlite3.connect(str(db))
        try:
            (n,) = conn.execute(
                "SELECT COUNT(*) FROM threads WHERE model_provider = ?", (provider,)
            ).fetchone()
            return n
        finally:
            conn.close()

    def test_wrap_unwrap_round_trips_thread_providers(
        self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        gui_db = tmp_path / ".codex" / "sqlite" / "state_5.sqlite"
        cli_db = tmp_path / ".codex" / "state_5.sqlite"
        self._seed_threads(gui_db, [("a", "openai"), ("b", "headroom"), ("c", "anthropic")])
        self._seed_threads(cli_db, [("d", "openai")])

        wrap_result = runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])
        assert wrap_result.exit_code == 0, wrap_result.output
        # Native threads are now visible under the headroom provider menu;
        # third-party providers are left untouched.
        assert self._count(gui_db, "headroom") == 2
        assert self._count(gui_db, "openai") == 0
        assert self._count(gui_db, "anthropic") == 1
        assert self._count(cli_db, "headroom") == 1

        with patch("headroom.cli.wrap._stop_local_proxy_for_unwrap", return_value="stopped"):
            unwrap_result = runner.invoke(main, ["unwrap", "codex", "--port", "8787"])
        assert unwrap_result.exit_code == 0, unwrap_result.output
        # Back to native so the unproxied Codex menu is whole again.
        assert self._count(gui_db, "openai") == 2
        assert self._count(gui_db, "headroom") == 0
        assert self._count(gui_db, "anthropic") == 1
        assert self._count(cli_db, "openai") == 1


# ---------------------------------------------------------------------------
# Subscription routing: openai_base_url intercepts ChatGPT plan traffic
# ---------------------------------------------------------------------------


class TestSubscriptionRouting:
    """Codex subscription (ChatGPT plan) bypasses OPENAI_BASE_URL and the
    custom model_provider; it uses the built-in ``openai`` provider whose
    base_url defaults to ``https://chatgpt.com/backend-api/codex``.
    Setting ``openai_base_url`` overrides that default for all auth modes."""

    def test_inject_writes_openai_base_url(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)

        wrap_mod._inject_codex_provider_config(8787)

        content = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
        assert 'openai_base_url = "http://127.0.0.1:8787/v1"' in content

    def test_inject_preserves_multiline_inline_profile_overrides(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Keys nested in a multi-line inline profiles table are not root keys."""
        from headroom.providers.codex.config_toml import loads_codex_config

        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir(parents=True)
        config_file.write_text(
            'profiles = {\n  work = {\n    model_provider = "company",\n  },\n}\n',
            encoding="utf-8",
        )

        wrap_mod._inject_codex_provider_config(8787)

        parsed = loads_codex_config(config_file.read_text(encoding="utf-8"))
        assert parsed["model_provider"] == "headroom"
        assert parsed["openai_base_url"] == "http://127.0.0.1:8787/v1"
        assert parsed["profiles"]["work"] == {"model_provider": "company"}

    def test_inject_emits_requires_openai_auth_for_chatgpt(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        (config_dir / "auth.json").write_text('{"auth_mode": "chatgpt"}', encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)

        assert "requires_openai_auth = true" in (config_dir / "config.toml").read_text(
            encoding="utf-8"
        )

    def test_inject_omits_requires_openai_auth_for_api_key(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        (config_dir / "auth.json").write_text('{"auth_mode": "apikey"}', encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)

        assert "requires_openai_auth" not in (config_dir / "config.toml").read_text(
            encoding="utf-8"
        )

    def test_openai_base_url_port_updates_on_rewrap(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)

        wrap_mod._inject_codex_provider_config(8787)
        wrap_mod._inject_codex_provider_config(9999)

        content = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
        assert 'openai_base_url = "http://127.0.0.1:9999/v1"' in content
        assert 'openai_base_url = "http://127.0.0.1:8787/v1"' not in content

    def test_openai_base_url_removed_on_unwrap(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        original = '[profiles.default]\nmodel = "gpt-4o"\n'
        config_file.write_text(original, encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)
        assert 'openai_base_url = "http://127.0.0.1:8787/v1"' in config_file.read_text(
            encoding="utf-8"
        )

        wrap_mod._restore_codex_provider_config()
        assert config_file.read_text(encoding="utf-8") == original

    def test_strip_cleans_orphaned_openai_base_url(self) -> None:
        """Safety net: orphaned root openai_base_url lines are cleaned up.

        Wrap only ever writes these keys at the document root; the same key
        inside a [profiles.*] table is a user override and stays.
        """
        content = (
            'openai_base_url = "http://127.0.0.1:8787/v1"\n\n'
            '[profiles.default]\nmodel = "gpt-4o"\nopenai_base_url = "http://127.0.0.1:9999/v1"\n'
        )
        cleaned = wrap_mod._strip_codex_headroom_blocks(content)
        assert "127.0.0.1:8787" not in cleaned
        assert 'openai_base_url = "http://127.0.0.1:9999/v1"' in cleaned
        assert 'model = "gpt-4o"' in cleaned

    def test_no_env_key_in_injected_provider(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """env_key must be absent so Codex doesn't require OPENAI_API_KEY.

        Codex treats env_key as a hard requirement — if the env var is missing
        it throws "Missing environment variable" at startup.  Subscription
        (ChatGPT Plus) users don't have OPENAI_API_KEY set, so injecting
        env_key breaks them (issue #393).
        """
        _set_test_home(monkeypatch, tmp_path)

        wrap_mod._inject_codex_provider_config(8787)

        content = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
        assert "env_key" not in content


# ---------------------------------------------------------------------------
# Custom upstream preservation (#1614): wrap must not silently reroute a
# pre-existing custom [model_providers.*] base_url to api.openai.com.
# ---------------------------------------------------------------------------


class TestDetectCustomCodexUpstreamBaseUrl:
    """Unit tests for the detection helper used by ``_inject_codex_provider_config``."""

    def test_no_config_returns_none(self) -> None:
        assert wrap_mod._detect_custom_codex_upstream_base_url("") is None

    def test_no_custom_provider_returns_none(self) -> None:
        content = (
            'model_provider = "openai"\n\n'
            "[model_providers.openai]\n"
            'base_url = "https://api.openai.com/v1"\n'
        )
        assert wrap_mod._detect_custom_codex_upstream_base_url(content) is None

    def test_sole_candidate_used_without_explicit_selection(self) -> None:
        """Matches the #1614 repro: a custom table with no static top-level pin."""
        content = (
            "[model_providers.freemodel]\n"
            'base_url = "https://api.freemodel.dev"\n'
            'wire_api = "responses"\n'
        )
        assert (
            wrap_mod._detect_custom_codex_upstream_base_url(content) == "https://api.freemodel.dev"
        )

    def test_explicit_top_level_selection_wins(self) -> None:
        content = (
            'model_provider = "freemodel"\n\n'
            "[model_providers.freemodel]\n"
            'base_url = "https://api.freemodel.dev"\n\n'
            "[model_providers.other]\n"
            'base_url = "https://api.other.example"\n'
        )
        assert (
            wrap_mod._detect_custom_codex_upstream_base_url(content) == "https://api.freemodel.dev"
        )

    def test_was_comment_recovers_selection_on_rewrap(self) -> None:
        """After a prior wrap, model_provider reads 'headroom  # was: freemodel'."""
        content = (
            'model_provider = "headroom"  # was: freemodel\n\n'
            "[model_providers.freemodel]\n"
            'base_url = "https://api.freemodel.dev"\n'
        )
        assert (
            wrap_mod._detect_custom_codex_upstream_base_url(content) == "https://api.freemodel.dev"
        )

    def test_ambiguous_multiple_candidates_returns_none(self) -> None:
        content = (
            "[model_providers.freemodel]\n"
            'base_url = "https://api.freemodel.dev"\n\n'
            "[model_providers.other]\n"
            'base_url = "https://api.other.example"\n'
        )
        assert wrap_mod._detect_custom_codex_upstream_base_url(content) is None

    def test_builtin_provider_tables_excluded(self) -> None:
        content = (
            'model_provider = "openai"\n\n'
            "[model_providers.openai]\n"
            'base_url = "https://api.openai.com/v1"\n\n'
            "[model_providers.anthropic]\n"
            'base_url = "https://api.anthropic.com/v1"\n'
        )
        assert wrap_mod._detect_custom_codex_upstream_base_url(content) is None

    def test_own_headroom_table_excluded(self) -> None:
        content = (
            'model_provider = "headroom"\n\n'
            "[model_providers.headroom]\n"
            'base_url = "http://127.0.0.1:8787/v1"\n'
        )
        assert wrap_mod._detect_custom_codex_upstream_base_url(content) is None


class TestInjectPreservesCustomUpstreamBaseUrl:
    """``_inject_codex_provider_config`` must preserve a pre-existing custom
    provider's ``base_url`` instead of silently rerouting to api.openai.com."""

    def test_inject_returns_and_carries_custom_base_url(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        config_file.write_text(
            "[model_providers.freemodel]\n"
            'base_url = "https://api.freemodel.dev"\n'
            'wire_api = "responses"\n',
            encoding="utf-8",
        )

        result = wrap_mod._inject_codex_provider_config(8787)

        assert result == "https://api.freemodel.dev"
        content = config_file.read_text(encoding="utf-8")
        parsed = tomllib.loads(content)
        headers = parsed["model_providers"]["headroom"]["env_http_headers"]
        assert (
            headers[wrap_mod._UPSTREAM_BASE_URL_HEADER_NAME] == wrap_mod._UPSTREAM_BASE_URL_ENV_VAR
        )
        # The user's own table is left untouched — only headroom's own is managed.
        assert parsed["model_providers"]["freemodel"]["base_url"] == "https://api.freemodel.dev"

    def test_inject_without_custom_provider_returns_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)

        result = wrap_mod._inject_codex_provider_config(8787)

        assert result is None
        content = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
        assert wrap_mod._UPSTREAM_BASE_URL_HEADER_NAME not in content

    def test_preserved_upstream_survives_rewrap_and_port_change(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        config_file.write_text(
            'model_provider = "freemodel"\n\n'
            "[model_providers.freemodel]\n"
            'base_url = "https://api.freemodel.dev"\n',
            encoding="utf-8",
        )

        first = wrap_mod._inject_codex_provider_config(8787)
        second = wrap_mod._inject_codex_provider_config(9999)  # port change / re-wrap

        assert first == "https://api.freemodel.dev"
        assert second == "https://api.freemodel.dev"
        content = config_file.read_text(encoding="utf-8")
        parsed = tomllib.loads(content)
        assert parsed["model_providers"]["headroom"]["base_url"] == "http://127.0.0.1:9999/v1"
        headers = parsed["model_providers"]["headroom"]["env_http_headers"]
        assert (
            headers[wrap_mod._UPSTREAM_BASE_URL_HEADER_NAME] == wrap_mod._UPSTREAM_BASE_URL_ENV_VAR
        )


class TestInjectAvoidsDuplicateTopLevelKeys:
    """Wrap must not produce a TOML-validity-breaking duplicate-key error.

    Codex's ``config.toml`` is parsed strictly: two top-level
    ``model_provider = …`` (or two ``openai_base_url = …``) declarations
    cause ``codex`` to refuse to start with
    ``Error loading config.toml: …: …:1: duplicate key``.  The injector
    used to unconditionally prepend a top-level block, breaking any user
    who had already configured their own provider (e.g. ``ccswitch``).
    """

    def test_inject_does_not_create_duplicate_model_provider(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        config_file.write_text(
            'model_provider = "ccswitch"\n'
            'openai_base_url = "http://llm-gateway-proxy/v1"\n'
            'model = "azure-gpt-5_5"\n'
            "\n"
            "[model_providers.ccswitch]\n"
            'name = "OpenAI"\n'
            'base_url = "http://llm-gateway-proxy/v1"\n'
            'wire_api = "responses"\n',
            encoding="utf-8",
        )

        wrap_mod._inject_codex_provider_config(8787)

        content = config_file.read_text(encoding="utf-8")
        # The wrapped file must be TOML-parseable — duplicate keys were
        # the failure mode the user reported.
        tomllib.loads(content)
        # No duplicate top-level key for either redirectable key.
        assert content.count("model_provider =") == 1
        assert content.count("openai_base_url =") == 1
        # And the rewritten values are the headroom ones.
        assert 'model_provider = "headroom"' in content
        assert 'openai_base_url = "http://127.0.0.1:8787/v1"' in content

    @pytest.mark.parametrize("blank", ["", "   ", "\n\t\n"])
    def test_redirect_existing_top_level_keys_noop_on_blank(self, blank: str) -> None:
        # No redirectable keys to rewrite in blank/whitespace content — the
        # helper returns it unchanged so the caller falls back to prepending
        # the marker-delimited top-level block.
        assert wrap_mod._redirect_existing_top_level_keys(blank, 8787) == blank

    @pytest.mark.parametrize("sep", [" ", "\x85"])
    def test_redirect_leaves_provider_text_inside_single_line_string(self, sep: str) -> None:
        # TOML allows U+2028 and U+0085 inside a single-line string, so the
        # text after them is still part of the value, not a root assignment.
        content = f"notes = 'hello{sep}model_provider = \"company\"{sep}world'\n"
        assert wrap_mod._redirect_existing_top_level_keys(content, 8787) == content
        assert not wrap_mod._has_redirectable_top_level_key(content, "model_provider")

    def test_inject_preserves_user_value_in_trailing_comment(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        config_file.write_text(
            'model_provider = "ccswitch"\nopenai_base_url = "http://llm-gateway-proxy/v1"\n',
            encoding="utf-8",
        )

        wrap_mod._inject_codex_provider_config(8787)

        content = config_file.read_text(encoding="utf-8")
        # Original value kept in a comment so the user can recover it.
        # The comment intentionally drops the surrounding quotes — the
        # value is a single TOML string and the comment is human-facing.
        assert "was: ccswitch" in content
        assert "was: http://llm-gateway-proxy/v1" in content

    def test_inject_rewrap_updates_existing_redirected_keys(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Idempotent re-wrap on a config that already has top-level keys."""
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        config_file.write_text('model_provider = "ccswitch"\n', encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)
        wrap_mod._inject_codex_provider_config(9999)  # port change

        content = config_file.read_text(encoding="utf-8")
        tomllib.loads(content)
        assert content.count("model_provider =") == 1
        assert 'model_provider = "headroom"' in content
        # Port updated in the openai_base_url we injected.
        assert 'openai_base_url = "http://127.0.0.1:9999/v1"' in content
        assert 'openai_base_url = "http://127.0.0.1:8787/v1"' not in content

    def test_inject_empty_file_still_uses_marker_block(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """No existing top-level keys → fall back to the marker-delimited block."""
        _set_test_home(monkeypatch, tmp_path)
        wrap_mod._inject_codex_provider_config(8787)

        content = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
        assert wrap_mod._CODEX_TOP_LEVEL_MARKER in content
        assert 'model_provider = "headroom"' in content
        assert 'openai_base_url = "http://127.0.0.1:8787/v1"' in content
        assert "[model_providers.headroom]" in content

    def test_inject_replaces_existing_headroom_provider_table(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Existing headroom provider table must not create duplicate TOML keys."""
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        config_file.write_text(
            "[model_providers.headroom]\n"
            'name = "Existing custom headroom"\n'
            'base_url = "http://example.invalid/v1"\n'
            "supports_websockets = true\n"
            'env_http_headers = { "X-Headroom-Project" = "HEADROOM_PROJECT" }\n'
            "\n"
            "[profiles.default]\n"
            'model = "gpt-5"\n'
        )

        wrap_mod._inject_codex_provider_config(8787)
        content = config_file.read_text()

        tomllib.loads(content)
        assert content.count("[model_providers.headroom]") == 1
        assert content.count("env_http_headers") == 1
        assert 'base_url = "http://127.0.0.1:8787/v1"' in content
        assert 'env_http_headers = { "X-Headroom-Project" = "HEADROOM_PROJECT" }' in content
        assert "[profiles.default]" in content
        assert 'model = "gpt-5"' in content

    def test_inject_replaces_legacy_nested_subtable_format(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Legacy ``wrap`` output used a nested
        ``[model_providers.headroom.env_http_headers]`` sub-table instead of
        today's inline table. The strip must consume the sub-table as well:
        leaving it behind makes the re-injected inline ``env_http_headers``
        key a duplicate TOML key and invalidates the whole config (seen in
        the wild as ``TOMLDecodeError: Cannot declare ('model_providers',
        'headroom') twice``).
        """
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        config_file.write_text(
            "[profiles.default]\n"
            'model = "gpt-5"\n'
            "\n"
            "[model_providers.headroom]\n"
            'base_url = "http://127.0.0.1:8787/v1"\n'
            'name = "OpenAI via Headroom proxy"\n'
            "requires_openai_auth = true\n"
            "supports_websockets = true\n"
            "\n"
            "[model_providers.headroom.env_http_headers]\n"
            'X-Headroom-Project = "HEADROOM_PROJECT"\n'
            "\n"
            "[notice]\n"
            "hide_rate_limit_model_nudge = true\n"
        )

        wrap_mod._inject_codex_provider_config(8787)
        content = config_file.read_text()

        parsed = tomllib.loads(content)  # must not raise: the original bug did
        assert content.count("[model_providers.headroom]") == 1
        assert "[model_providers.headroom.env_http_headers]" not in content
        assert content.count("env_http_headers") == 1  # inline form from the injection
        assert parsed["model_providers"]["headroom"]["base_url"] == "http://127.0.0.1:8787/v1"
        assert parsed["model_providers"]["headroom"]["env_http_headers"] == {
            "X-Headroom-Project": "HEADROOM_PROJECT"
        }
        assert parsed["profiles"]["default"]["model"] == "gpt-5"
        assert parsed["notice"] == {"hide_rate_limit_model_nudge": True}

    def test_inject_preserves_array_table_after_legacy_provider_table(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Provider cleanup must stop before an unrelated TOML array table."""
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir()
        config_file.write_text(
            "[model_providers.headroom]\n"
            'base_url = "http://127.0.0.1:8787/v1"\n\n'
            "[[profiles.custom.entries]]\n"
            'name = "preserve"\n'
        )

        wrap_mod._inject_codex_provider_config(8787)

        parsed = tomllib.loads(config_file.read_text())
        assert parsed["profiles"]["custom"]["entries"] == [{"name": "preserve"}]
        assert parsed["model_providers"]["headroom"]["base_url"] == "http://127.0.0.1:8787/v1"

    def test_inject_leaves_invalid_provider_config_unchanged(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Provider injection must not overwrite a config that cannot validate."""
        _set_test_home(monkeypatch, tmp_path)
        config_file = tmp_path / ".codex" / "config.toml"
        config_file.parent.mkdir()
        original = 'broken = [\n[model_providers.headroom]\nbase_url = "http://127.0.0.1:8787/v1"\n'
        config_file.write_text(original)

        wrap_mod._inject_codex_provider_config(8787)

        assert config_file.read_text() == original

    def test_unwrap_restores_prior_headroom_provider_table(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Pre-wrap headroom provider table is restored from snapshot."""
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        original = (
            "[model_providers.headroom]\n"
            'name = "Existing custom headroom"\n'
            'base_url = "http://example.invalid/v1"\n'
            "supports_websockets = true\n"
            'env_http_headers = { "X-Headroom-Project" = "HEADROOM_PROJECT" }\n'
        )
        config_file.write_text(original)

        wrap_mod._inject_codex_provider_config(8787)
        status, _ = wrap_mod._restore_codex_provider_config()

        assert status == "restored"
        assert config_file.read_text() == original

    def test_unwrap_restores_prior_model_provider_after_rewrite(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The snapshot mechanism must still restore the pre-wrap state byte-for-byte."""
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        original = 'model_provider = "ccswitch"\nopenai_base_url = "http://llm-gateway-proxy/v1"\n'
        config_file.write_text(original, encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)

        status, _ = wrap_mod._restore_codex_provider_config()
        assert status == "restored"
        assert config_file.read_text(encoding="utf-8") == original


# ---------------------------------------------------------------------------
# Integration tests: full `headroom wrap codex` / `headroom unwrap codex`
# ---------------------------------------------------------------------------


def test_wrap_codex_prepare_only_creates_backup_and_config(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = 'model_provider = "openai"\n'
    config_file.write_text(original, encoding="utf-8")

    result = runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])

    assert result.exit_code == 0, result.output
    assert 'model_provider = "headroom"' in config_file.read_text(encoding="utf-8")
    backup = tmp_path / ".codex" / "config.toml.headroom-backup"
    assert backup.exists()
    assert backup.read_text(encoding="utf-8") == original


def test_wrap_codex_aborts_before_mutating_config_when_proxy_deps_missing(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = 'model_provider = "openai"\n'
    config_file.write_text(original, encoding="utf-8")

    with patch("headroom.cli.wrap.ensure_proxy_dependencies", side_effect=SystemExit(1)):
        result = runner.invoke(
            main,
            ["wrap", "codex", "--prepare-only", "--no-serena", "--port", "8787"],
        )

    assert result.exit_code == 1, result.output
    assert config_file.read_text(encoding="utf-8") == original
    assert "[mcp_servers.headroom]" not in config_file.read_text(encoding="utf-8")
    assert not (tmp_path / ".codex" / "config.toml.headroom-backup").exists()


def test_wrap_codex_skips_proxy_dependency_check_with_no_proxy(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text('model_provider = "openai"\n', encoding="utf-8")

    with patch(
        "headroom.cli.wrap.ensure_proxy_dependencies",
        side_effect=AssertionError("should not run with --no-proxy"),
    ):
        result = runner.invoke(
            main,
            [
                "wrap",
                "codex",
                "--prepare-only",
                "--no-proxy",
                "--no-serena",
                "--port",
                "8787",
            ],
        )

    assert result.exit_code == 0, result.output


def test_wrap_codex_registers_mcp_when_codex_home_does_not_exist_yet(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """MCP must register on a machine where Codex was installed but never launched.

    ``CodexRegistrar.detect()`` is just ``~/.codex`` being a directory, and that
    directory used to be created as a side effect of writing the rtk guidance
    into ``$CODEX_HOME/AGENTS.md``. Once the CLI context tools were removed,
    nothing created it, so detect() said "Codex not detected" and Headroom
    silently skipped MCP registration — leaving every compression marker the
    proxy emits unresolvable, with no error shown.

    Every other codex test pre-creates ``~/.codex``, which is exactly why none of
    them caught it; this one deliberately does not.
    """
    _set_test_home(monkeypatch, tmp_path)
    codex_dir = tmp_path / ".codex"
    assert not codex_dir.exists()  # the whole point

    result = runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])

    assert result.exit_code == 0, result.output
    config = codex_dir / "config.toml"
    assert config.exists(), "wrap codex did not persist config in the durable Codex home"
    assert "[mcp_servers.headroom]" in config.read_text(encoding="utf-8")
    assert "not detected" not in result.output


def test_wrap_codex_prepare_only_respects_codex_home(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    codex_home = tmp_path / "custom-codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    result = runner.invoke(
        main,
        ["wrap", "codex", "--prepare-only", "--no-serena", "--port", "8787"],
    )

    assert result.exit_code == 0, result.output
    config_file = codex_home / "config.toml"
    assert config_file.exists()
    content = config_file.read_text(encoding="utf-8")
    assert 'model_provider = "headroom"' in content
    assert "[mcp_servers.headroom]" in content
    assert not (tmp_path / ".codex" / "config.toml").exists()


def test_wrap_codex_launch_uses_durable_codex_home(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    codex_home = tmp_path / "custom-codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    config_file = codex_home / "config.toml"
    auth_file = codex_home / "auth.json"
    original_config = '[profiles.default]\nmodel = "gpt-4o"\n'
    original_auth = '{"auth_mode": "apikey"}'
    config_file.write_text(original_config, encoding="utf-8")
    auth_file.write_text(original_auth, encoding="utf-8")

    launch_env: dict[str, str] = {}
    rollout = codex_home / "sessions" / "2026" / "07" / "14" / "rollout-thread.jsonl"

    def fake_launch(
        *,
        binary: str,
        args: tuple,
        env: dict[str, str],
        port: int,
        no_proxy: bool,
        tool_label: str,
        env_vars_display: list[str],
        **kwargs: object,
    ) -> None:
        del args, port, no_proxy, tool_label, env_vars_display, kwargs
        assert binary == "/fake/codex"
        launch_env.update(env)
        assert Path(env["CODEX_HOME"]) == codex_home
        rollout.parent.mkdir(parents=True)
        rollout.write_text('{"type":"session_meta"}\n', encoding="utf-8")

    with patch(
        "headroom.cli.wrap.shutil.which",
        side_effect=lambda cmd: "/fake/codex" if cmd == "codex" else None,
    ):
        with patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch):
            result = runner.invoke(
                main,
                [
                    "wrap",
                    "codex",
                    "--port",
                    "8787",
                    "--no-tokensave",
                    "--no-serena",
                ],
            )

    assert result.exit_code == 0, result.output
    assert launch_env["CODEX_HOME"] == str(codex_home)
    assert launch_env["OPENAI_BASE_URL"] == "http://127.0.0.1:8787/v1"
    persisted_config = config_file.read_text(encoding="utf-8")
    assert original_config in persisted_config
    assert "[mcp_servers.headroom]" in persisted_config
    assert 'model_provider = "headroom"' not in persisted_config
    assert "[model_providers.headroom]" not in persisted_config
    assert auth_file.read_text(encoding="utf-8") == original_auth
    assert rollout.read_text(encoding="utf-8") == '{"type":"session_meta"}\n'


def test_codex_session_launch_settings_keep_routing_process_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    codex_home = tmp_path / "custom-codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setattr(wrap_mod, "_project_name_from_cwd", lambda: None)
    config_file = codex_home / "config.toml"
    original_config = 'model = "gpt-5"\n'
    config_file.write_text(original_config, encoding="utf-8")

    args, env, display = wrap_mod._codex_session_launch_settings(
        port=9898,
        codex_args=("exec", "hello"),
        environ={"CODEX_HOME": str(codex_home)},
    )

    assert args == (
        "--config",
        'openai_base_url="http://127.0.0.1:9898/v1"',
        "exec",
        "hello",
    )
    assert env["CODEX_HOME"] == str(codex_home)
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:9898/v1"
    assert display == [
        "OPENAI_BASE_URL=http://127.0.0.1:9898/v1",
        wrap_mod._CODEX_EMBEDDED_MODE_NOTE,
    ]
    assert config_file.read_text(encoding="utf-8") == original_config


def test_codex_session_launch_settings_accept_multiline_inline_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # #4378: Codex accepts an inline table split across lines.
    _set_test_home(monkeypatch, tmp_path)
    codex_home = tmp_path / "custom-codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setattr(wrap_mod, "_project_name_from_cwd", lambda: None)
    config_file = codex_home / "config.toml"
    original_config = (
        'model = "gpt-5"\n\n'
        "[mcp_servers.dingtalk]\n"
        'command = "npx"\n'
        "env = {\n"
        '  DINGTALK_Client_ID = "**********",\n'
        "  \n"
        "    }\n"
    )
    config_file.write_text(original_config, encoding="utf-8")

    args, env, _ = wrap_mod._codex_session_launch_settings(
        port=9898,
        codex_args=("exec", "hello"),
        environ={"CODEX_HOME": str(codex_home)},
    )

    assert args[:2] == ("--config", 'openai_base_url="http://127.0.0.1:9898/v1"')
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:9898/v1"
    assert config_file.read_text(encoding="utf-8") == original_config


def test_codex_session_launch_settings_preserve_custom_provider_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    codex_home = tmp_path / "custom-codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setattr(wrap_mod, "_project_name_from_cwd", lambda: None)
    config_file = codex_home / "config.toml"
    original_config = (
        '[profiles.work]\nmodel_provider = "company"\n\n'
        '[model_providers.company]\nbase_url = "https://api.example.test/v1"\n'
    )
    config_file.write_text(original_config, encoding="utf-8")

    args, env, display = wrap_mod._codex_session_launch_settings(
        port=9898,
        codex_args=("--profile", "work"),
        environ={"CODEX_HOME": str(codex_home)},
    )

    assert "model_provider=headroom" not in " ".join(args)
    # Bare dotted keys — Codex (0.144.x) silently ignores quoted segments (#2358).
    assert 'model_providers.company.base_url="http://127.0.0.1:9898/v1"' in args
    assert "model_providers.company.supports_websockets=true" in args
    assert (
        "model_providers.company.env_http_headers.X-Headroom-Base-Url"
        '="HEADROOM_CODEX_UPSTREAM_BASE_URL"'
    ) in args
    assert env[wrap_mod._UPSTREAM_BASE_URL_ENV_VAR] == "https://api.example.test/v1"
    # Custom-provider routing also goes through --config, so the note applies (#3888).
    assert display[-1] == wrap_mod._CODEX_EMBEDDED_MODE_NOTE
    assert config_file.read_text(encoding="utf-8") == original_config


def test_codex_dotted_key_emits_bare_segments_when_safe() -> None:
    """#2358: quoted segments are silently ignored by Codex's --config parser."""
    assert (
        wrap_mod._codex_dotted_key("model_providers", "litellm_prod", "base_url")
        == "model_providers.litellm_prod.base_url"
    )
    # Hyphens are valid in bare keys (header names under env_http_headers).
    assert (
        wrap_mod._codex_dotted_key("env_http_headers", "X-Headroom-Base-Url")
        == "env_http_headers.X-Headroom-Base-Url"
    )


def test_codex_dotted_key_quotes_only_unsafe_segments() -> None:
    # A provider name that would corrupt the dotted path if emitted bare keeps
    # its quotes; every safe neighbor stays bare.
    assert (
        wrap_mod._codex_dotted_key("model_providers", "my.provider", "base_url")
        == 'model_providers."my.provider".base_url'
    )


def test_wrap_codex_rejects_custom_provider_without_upstream_base_url(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    codex_home = tmp_path / "custom-codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    (codex_home / "config.toml").write_text(
        'model_provider = "company"\n[model_providers.company]\nname = "Company"\n',
        encoding="utf-8",
    )

    def fake_launch(**kwargs: object) -> None:
        configure_launch = kwargs["configure_launch"]
        assert callable(configure_launch)
        configure_launch(
            8787,
            kwargs["args"],
            kwargs["env"],
            kwargs["env_vars_display"],
        )

    with patch(
        "headroom.cli.wrap.shutil.which",
        side_effect=lambda cmd: "/fake/codex" if cmd == "codex" else None,
    ):
        with patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch):
            result = runner.invoke(
                main,
                [
                    "wrap",
                    "codex",
                    "--port",
                    "8787",
                    "--no-mcp",
                    "--no-tokensave",
                    "--no-serena",
                ],
            )

    assert result.exit_code != 0
    assert "custom provider 'company' has no upstream base_url" in result.output


def test_wrap_codex_routes_model_provider_selected_by_config_argument(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    codex_home = tmp_path / "custom-codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setattr(wrap_mod, "_project_name_from_cwd", lambda: None)
    (codex_home / "config.toml").write_text(
        '[model_providers.company]\nbase_url = "https://api.example.test/v1"\n',
        encoding="utf-8",
    )
    configured_env: dict[str, str] = {}

    def fake_launch(**kwargs: object) -> None:
        configure_launch = kwargs["configure_launch"]
        assert callable(configure_launch)
        _, env, _ = configure_launch(
            8787,
            kwargs["args"],
            kwargs["env"],
            kwargs["env_vars_display"],
        )
        configured_env.update(env)

    with patch(
        "headroom.cli.wrap.shutil.which",
        side_effect=lambda cmd: "/fake/codex" if cmd == "codex" else None,
    ):
        with patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch):
            result = runner.invoke(
                main,
                [
                    "wrap",
                    "codex",
                    "--no-mcp",
                    "--no-tokensave",
                    "--no-serena",
                    "--",
                    "--config",
                    'model_provider="company"',
                ],
            )

    assert result.exit_code == 0, result.output
    assert configured_env[wrap_mod._UPSTREAM_BASE_URL_ENV_VAR] == ("https://api.example.test/v1")


def test_unwrap_codex_without_codex_home_warns_on_ambiguous_noop(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    codex_home = tmp_path / "custom-codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    wrap_result = runner.invoke(
        main,
        [
            "wrap",
            "codex",
            "--prepare-only",
            "--no-mcp",
            "--no-serena",
            "--port",
            "8787",
        ],
    )

    assert wrap_result.exit_code == 0, wrap_result.output
    config_file = codex_home / "config.toml"
    assert 'openai_base_url = "http://127.0.0.1:8787/v1"' in config_file.read_text(encoding="utf-8")

    monkeypatch.delenv("CODEX_HOME", raising=False)
    unwrap_result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert unwrap_result.exit_code == 0, unwrap_result.output
    assert "Warning: found no Headroom wrap markers in the default Codex config" in (
        unwrap_result.output
    )
    assert "If you wrapped Codex with CODEX_HOME" in unwrap_result.output
    assert "CODEX_HOME=/path/to/codex-home headroom unwrap codex" in unwrap_result.output
    assert "Nothing to undo" in unwrap_result.output
    assert 'openai_base_url = "http://127.0.0.1:8787/v1"' in config_file.read_text(encoding="utf-8")


def test_start_proxy_uses_separate_session_for_signal_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Proxy child should not receive Ctrl-C intended for the wrapped CLI."""
    popen_kwargs: dict[str, object] = {}

    class FakeProc:
        returncode = None

        def poll(self) -> None:
            return None

    def fake_popen(*args: object, **kwargs: object) -> FakeProc:
        popen_kwargs.update(kwargs)
        return FakeProc()

    monkeypatch.setattr(wrap_mod, "_get_log_path", lambda port=None: tmp_path / "proxy.log")
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda port: True)
    monkeypatch.setattr(wrap_mod.subprocess, "Popen", fake_popen)

    proc = wrap_mod._start_proxy(8787, agent_type="codex")

    assert isinstance(proc, FakeProc)
    assert popen_kwargs["start_new_session"] == (wrap_mod.os.name == "posix")


@pytest.mark.parametrize("agent_type", ["claude", "codex", "cursor"])
def test_start_proxy_does_not_apply_agent_90_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, agent_type: str
) -> None:
    """Wrapped coding agents keep agent-savings opt-in by default."""
    # Clean baseline: the proxy's out-of-box coding profile seeds these into the
    # process env at startup (``seed_proxy_env_defaults``), which another test in
    # the shard can leave behind in ``os.environ``. This test is about what the
    # WRAPPER adds, so start from an unset env rather than inheriting pollution.
    for _var in (
        "HEADROOM_SAVINGS_PROFILE",
        "HEADROOM_TARGET_RATIO",
        "HEADROOM_MAX_ITEMS",
        "HEADROOM_SMART_CRUSHER_COMPACTION",
    ):
        monkeypatch.delenv(_var, raising=False)
    popen_kwargs: dict[str, object] = {}

    class FakeProc:
        returncode = None

        def poll(self) -> None:
            return None

    def fake_popen(*args: object, **kwargs: object) -> FakeProc:
        popen_kwargs.update(kwargs)
        return FakeProc()

    monkeypatch.setattr(wrap_mod, "_get_log_path", lambda port=None: tmp_path / "proxy.log")
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda port: True)
    monkeypatch.setattr(wrap_mod.subprocess, "Popen", fake_popen)

    wrap_mod._start_proxy(8787, agent_type=agent_type)

    env = popen_kwargs["env"]
    assert isinstance(env, dict)
    assert "HEADROOM_SAVINGS_PROFILE" not in env
    assert "HEADROOM_TARGET_RATIO" not in env
    assert "HEADROOM_MAX_ITEMS" not in env
    assert "HEADROOM_SMART_CRUSHER_COMPACTION" not in env


def test_start_proxy_preserves_explicit_savings_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """User-provided savings env vars should override wrapper defaults."""
    popen_kwargs: dict[str, object] = {}

    class FakeProc:
        returncode = None

        def poll(self) -> None:
            return None

    def fake_popen(*args: object, **kwargs: object) -> FakeProc:
        popen_kwargs.update(kwargs)
        return FakeProc()

    monkeypatch.setenv("HEADROOM_TARGET_RATIO", "0.20")
    monkeypatch.setenv("HEADROOM_MAX_ITEMS", "12")
    monkeypatch.setattr(wrap_mod, "_get_log_path", lambda port=None: tmp_path / "proxy.log")
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda port: True)
    monkeypatch.setattr(wrap_mod.subprocess, "Popen", fake_popen)

    wrap_mod._start_proxy(8787, agent_type="codex")

    env = popen_kwargs["env"]
    assert isinstance(env, dict)
    assert env["HEADROOM_TARGET_RATIO"] == "0.20"
    assert env["HEADROOM_MAX_ITEMS"] == "12"


def test_launch_tool_ignores_sigint_in_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl-C should be handled by the child CLI, not kill the proxy from wrapper."""
    signal_handlers: dict[object, object] = {}

    class FakeCompleted:
        returncode = 0

    monkeypatch.setattr(wrap_mod, "_ensure_proxy", lambda *args, **kwargs: (None, 8787))
    monkeypatch.setattr(
        wrap_mod.signal, "signal", lambda sig, fn: signal_handlers.setdefault(sig, fn)
    )
    monkeypatch.setattr(wrap_mod.subprocess, "run", lambda *args, **kwargs: FakeCompleted())

    with pytest.raises(SystemExit) as exc:
        wrap_mod._launch_tool(
            binary="codex",
            args=(),
            env={},
            port=8787,
            no_proxy=True,
            tool_label="CODEX",
            env_vars_display=[],
        )

    assert exc.value.code == 0
    assert signal_handlers[wrap_mod.signal.SIGINT] is wrap_mod._ignore_child_sigint


def test_wrap_codex_prepare_only_updates_stale_mcp_proxy_url(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        "# --- Headroom MCP server ---\n"
        "[mcp_servers.headroom]\n"
        'command = "headroom"\n'
        'args = ["mcp", "serve"]\n'
        "\n"
        "[mcp_servers.headroom.env]\n"
        'HEADROOM_PROXY_URL = "http://127.0.0.1:9000"\n'
        "# --- end Headroom MCP server ---\n",
        encoding="utf-8",
    )

    result = runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])

    assert result.exit_code == 0, result.output
    content = config_file.read_text(encoding="utf-8")
    parsed = tomllib.loads(content)
    expected = build_headroom_spec()
    headroom_mcp = parsed["mcp_servers"]["headroom"]
    assert "[mcp_servers.headroom]" in content
    assert headroom_mcp["command"] == expected.command
    assert headroom_mcp["args"] == list(expected.args)
    assert "env" not in headroom_mcp or "HEADROOM_PROXY_URL" not in headroom_mcp["env"]
    assert "http://127.0.0.1:9000" not in content


def test_wrap_codex_memory_prepare_only_uses_local_db_without_persisting_it(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("USER", "codex-user")
    project_dir = tmp_path / "project-a"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)
    backend_paths: list[str] = []
    imported_users: list[str] = []

    class FakeBackend:
        async def _ensure_initialized(self) -> None:
            return None

        async def close(self) -> None:
            return None

    class FakeClaudeCodeAdapter:
        def __init__(self, memory_dir: Path) -> None:
            self.memory_dir = memory_dir

    def fake_build_sync_backend(db_path: str) -> FakeBackend:
        backend_paths.append(db_path)
        return FakeBackend()

    async def fake_sync_import(
        backend: FakeBackend, adapter: FakeClaudeCodeAdapter, user_id: str
    ) -> int:
        imported_users.append(user_id)
        return 0

    with patch("headroom.memory.sync._build_sync_backend", side_effect=fake_build_sync_backend):
        with patch("headroom.memory.sync.sync_import", side_effect=fake_sync_import):
            with patch(
                "headroom.memory.sync_adapters.claude_code.ClaudeCodeAdapter",
                FakeClaudeCodeAdapter,
            ):
                with patch(
                    "headroom.memory.sync_adapters.claude_code.get_claude_memory_dir",
                    return_value=tmp_path / "claude-memory",
                ):
                    result = runner.invoke(
                        main,
                        [
                            "wrap",
                            "codex",
                            "--memory",
                            "--prepare-only",
                            "--no-mcp",
                            "--no-serena",
                        ],
                    )

    assert result.exit_code == 0, result.output
    assert backend_paths == [str(project_dir / ".headroom" / "memory.db")]
    assert imported_users == ["codex-user"]

    content = (tmp_path / ".codex" / "config.toml").read_text()
    assert "[mcp_servers.headroom_memory]" in content
    assert '"--user", "codex-user"' in content
    assert "--db" not in content


def test_wrap_codex_prepare_only_registers_serena_when_uvx_exists(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("HEADROOM_CODE_MEMORY", "serena")
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)

    def fake_which(cmd: str) -> str | None:
        if cmd == "uvx":
            return "/usr/local/bin/uvx"
        return None

    with patch("headroom.cli.wrap.shutil.which", side_effect=fake_which):
        # Serena is opted in; assert it lands in the codex config.
        result = runner.invoke(main, ["wrap", "codex", "--prepare-only"])

    assert result.exit_code == 0, result.output
    content = config_file.read_text(encoding="utf-8")
    assert "[mcp_servers.serena]" in content
    assert 'command = "/usr/local/bin/uvx"' in content
    assert '"--context", "codex"' in content


def test_wrap_codex_prepare_only_no_serena_skips_serena(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)

    result = runner.invoke(main, ["wrap", "codex", "--prepare-only", "--no-serena"])

    assert result.exit_code == 0, result.output
    assert "[mcp_servers.serena]" not in config_file.read_text(encoding="utf-8")


def test_unwrap_codex_restores_prior_config_end_to_end(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The bug report, reproduced: wrap → unwrap must round-trip cleanly."""
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = (
        "[profiles.default]\n"
        'model = "gpt-4o"\n'
        "\n"
        "[model_providers.openai]\n"
        'base_url = "https://api.openai.com/v1"\n'
    )
    config_file.write_text(original, encoding="utf-8")

    wrap_result = runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])
    assert wrap_result.exit_code == 0, wrap_result.output
    assert 'model_provider = "headroom"' in config_file.read_text(encoding="utf-8")

    stopped: list[int] = []

    with patch(
        "headroom.cli.wrap._stop_local_proxy_for_unwrap",
        side_effect=lambda port: stopped.append(port) or "stopped",
    ):
        unwrap_result = runner.invoke(main, ["unwrap", "codex", "--port", "9999"])
    assert unwrap_result.exit_code == 0, unwrap_result.output

    # Config must be byte-for-byte what the user had before wrap, and the
    # injected block must be gone — no more "Missing OPENAI_API_KEY" when the
    # proxy is stopped.
    assert config_file.read_text(encoding="utf-8") == original
    assert 'model_provider = "headroom"' not in config_file.read_text(encoding="utf-8")
    assert not (tmp_path / ".codex" / "config.toml.headroom-backup").exists()
    assert stopped == [9999]
    assert "Stopped local Headroom proxy on port 9999" in unwrap_result.output


def test_unwrap_codex_no_stop_proxy_leaves_proxy_alone(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "explicit-codex-home"))

    with patch("headroom.cli.wrap._stop_local_proxy_for_unwrap") as stop_proxy:
        result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    stop_proxy.assert_not_called()


def test_wrap_codex_memory_prepare_only_unwrap_removes_memory_mcp_without_prior_config(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("USER", "codex-user")
    project_dir = tmp_path / "project-a"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)

    class FakeBackend:
        async def _ensure_initialized(self) -> None:
            return None

        async def close(self) -> None:
            return None

    async def fake_sync_import(backend: FakeBackend, adapter: object, user_id: str) -> int:
        return 0

    with patch("headroom.memory.sync._build_sync_backend", return_value=FakeBackend()):
        with patch("headroom.memory.sync.sync_import", side_effect=fake_sync_import):
            with patch(
                "headroom.memory.sync_adapters.claude_code.ClaudeCodeAdapter",
                autospec=True,
            ):
                with patch(
                    "headroom.memory.sync_adapters.claude_code.get_claude_memory_dir",
                    return_value=tmp_path / "claude-memory",
                ):
                    wrap_result = runner.invoke(
                        main,
                        [
                            "wrap",
                            "codex",
                            "--memory",
                            "--prepare-only",
                            "--no-mcp",
                            "--no-serena",
                        ],
                    )

    assert wrap_result.exit_code == 0, wrap_result.output
    config_file = tmp_path / ".codex" / "config.toml"
    content = config_file.read_text()
    assert "[mcp_servers.headroom_memory]" in content
    assert '"--user", "codex-user"' in content

    with patch("headroom.cli.wrap._stop_local_proxy_for_unwrap") as stop_proxy:
        unwrap_result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert unwrap_result.exit_code == 0, unwrap_result.output
    assert not config_file.exists()
    assert not (tmp_path / ".codex" / "config.toml.headroom-backup").exists()
    stop_proxy.assert_not_called()


def test_wrap_codex_memory_launch_failure_unwrap_cleans_memory_only_config(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("USER", "codex-user")
    project_dir = tmp_path / "project-a"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)

    class FakeBackend:
        async def _ensure_initialized(self) -> None:
            return None

        async def close(self) -> None:
            return None

    async def fake_sync_import(backend: FakeBackend, adapter: object, user_id: str) -> int:
        return 0

    def fake_which(cmd: str) -> str | None:
        return None if cmd == "codex" else shutil.which(cmd)

    with patch("headroom.cli.wrap.shutil.which", side_effect=fake_which):
        with patch("headroom.memory.sync._build_sync_backend", return_value=FakeBackend()):
            with patch("headroom.memory.sync.sync_import", side_effect=fake_sync_import):
                with patch(
                    "headroom.memory.sync_adapters.claude_code.ClaudeCodeAdapter",
                    autospec=True,
                ):
                    with patch(
                        "headroom.memory.sync_adapters.claude_code.get_claude_memory_dir",
                        return_value=tmp_path / "claude-memory",
                    ):
                        wrap_result = runner.invoke(
                            main,
                            ["wrap", "codex", "--memory", "--no-mcp", "--no-serena"],
                        )

    assert wrap_result.exit_code == 1
    config_file = tmp_path / ".codex" / "config.toml"
    assert not config_file.exists()
    assert not (tmp_path / ".codex" / "config.toml.headroom-backup").exists()

    with patch("headroom.cli.wrap._stop_local_proxy_for_unwrap") as stop_proxy:
        unwrap_result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert unwrap_result.exit_code == 0, unwrap_result.output
    assert "Nothing to undo" in unwrap_result.output
    stop_proxy.assert_not_called()


def test_stop_local_proxy_for_unwrap_kills_identified_headroom_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    killed: list[tuple[int, int]] = []

    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda port: True)
    monkeypatch.setattr(wrap_mod, "_query_proxy_config", lambda port: {"pid": "12345"})
    monkeypatch.setattr(
        wrap_mod,
        "_kill_proxy_by_pid",
        lambda pid, port: killed.append((pid, port)) or True,
    )

    assert wrap_mod._stop_local_proxy_for_unwrap(8787) == "stopped"
    assert killed == [(12345, 8787)]


def test_stop_local_proxy_for_unwrap_refuses_unidentified_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda port: True)
    monkeypatch.setattr(wrap_mod, "_query_proxy_config", lambda port: None)

    with patch("headroom.cli.wrap._kill_proxy_by_pid") as kill_proxy:
        assert wrap_mod._stop_local_proxy_for_unwrap(8787) == "unidentified"

    kill_proxy.assert_not_called()


def _record_signals(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    calls: list[object] = []
    real_run = subprocess.run

    def run(args: list[str], **kwargs: Any) -> Any:
        if args[0] == "taskkill":
            calls.append(("run", args))
            return None
        return real_run(args, **kwargs)  # process lookups (ps, powershell) stay real

    monkeypatch.setattr(wrap_mod.os, "kill", lambda pid, sig: calls.append(("kill", pid)))
    monkeypatch.setattr(wrap_mod.subprocess, "run", run)
    monkeypatch.setattr(wrap_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda port: False)
    return calls


@pytest.mark.parametrize("bad_pid", [-1, 0, 1, True])
def test_kill_proxy_by_pid_never_signals_unsafe_pid(
    monkeypatch: pytest.MonkeyPatch, bad_pid: int
) -> None:
    """A listener-supplied PID of -1/0/1 must never reach os.kill or taskkill."""
    calls = _record_signals(monkeypatch)
    for plat in ("win32", "linux"):
        monkeypatch.setattr(wrap_mod.sys, "platform", plat)
        assert wrap_mod._kill_proxy_by_pid(bad_pid, 8787) is False
    assert calls == []


def test_kill_proxy_by_pid_never_signals_own_process(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_signals(monkeypatch)
    assert wrap_mod._kill_proxy_by_pid(wrap_mod.os.getpid(), 8787) is False
    assert calls == []


def test_kill_proxy_by_pid_never_signals_a_live_process_that_is_not_the_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A /health body naming another real process of the user must not get it killed.

    The victim's command line even mentions ``headroom proxy --port 8787`` (an
    ssh session to a dev box, say); only the listener on the port may be signalled.
    """
    calls = _record_signals(monkeypatch)
    real_platform = sys.platform
    victim = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
            "ssh",
            "devbox",
            "headroom proxy --port 8787",
        ]
    )
    try:
        for plat in ("win32", "linux", real_platform):
            monkeypatch.setattr(wrap_mod.sys, "platform", plat)
            assert wrap_mod._kill_proxy_by_pid(victim.pid, 8787) is False
        assert calls == []
        assert victim.poll() is None
    finally:
        monkeypatch.undo()  # os.kill is recorded above; really stop the child
        victim.kill()
        victim.wait()


def test_pids_from_netstat_reads_probed_listeners_whatever_the_locale() -> None:
    output = """
  Proto  Lokale Adresse         Remoteadresse          Status           PID
  TCP    0.0.0.0:8787           0.0.0.0:0              ABHOEREN         4242
  TCP    127.0.0.1:8787         0.0.0.0:0              ABHOEREN         4244
  TCP    192.168.1.5:8787       0.0.0.0:0              ABHOEREN         555
  TCP    127.0.0.1:8787         127.0.0.1:50000        HERGESTELLT      777
  TCP    0.0.0.0:18787          0.0.0.0:0              ABHOEREN         999
"""
    assert wrap_mod._pids_from_netstat(output, 8787) == {4242, 4244}


def _proc_hex(ip: str) -> str:
    """``ip`` as /proc/net/tcp writes it: the raw bytes, in host byte order, as hex."""
    raw = ipaddress.IPv4Address(ip).packed
    return (raw[::-1] if sys.byteorder == "little" else raw).hex().upper()


def test_pids_from_proc_reads_probed_listeners_from_kernel_tables(tmp_path: Path) -> None:
    """Linux fallback: socket inodes from /proc/net/tcp, owners from /proc/<pid>/fd.

    Only 127.0.0.1 and 0.0.0.0 count; 1.0.0.127 (127.0.0.1 with its bytes
    swapped) and a LAN address do not.
    """
    lo, anyaddr = _proc_hex("127.0.0.1"), _proc_hex("0.0.0.0")
    swapped, lan = _proc_hex("1.0.0.127"), _proc_hex("192.168.0.5")
    rest = "00000000:00000000 00:00000000 00000000  501 0"
    (tmp_path / "net").mkdir()
    (tmp_path / "net" / "tcp").write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
        f"   0: {lo}:2253 00000000:0000 0A {rest} 1111\n"
        f"   1: {lan}:2253 00000000:0000 0A {rest} 2222\n"
        f"   2: {lo}:2253 {lo}:C350 01 {rest} 3333\n"
        f"   3: {swapped}:2253 00000000:0000 0A {rest} 4444\n"
        f"   4: {anyaddr}:2253 00000000:0000 0A {rest} 5555\n",
        encoding="ascii",
    )
    owners = (("4242", "1111"), ("555", "2222"), ("777", "3333"), ("888", "4444"), ("999", "5555"))
    for pid, inode in owners:
        (tmp_path / pid / "fd").mkdir(parents=True)
        os.symlink(f"socket:[{inode}]", tmp_path / pid / "fd" / "3")
    (tmp_path / "self").mkdir()  # non-numeric entries are skipped

    assert wrap_mod._pids_from_proc(8787, tmp_path) == {4242, 999}


def test_pids_from_proc_skips_a_descriptor_that_closes_during_the_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A vanished fd must not hide the proxy's listening socket on a later fd."""
    (tmp_path / "net").mkdir()
    (tmp_path / "net" / "tcp").write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
        f"   0: {_proc_hex('127.0.0.1')}:2253 00000000:0000 0A "
        "00000000:00000000 00:00000000 00000000  501 0 1111\n",
        encoding="ascii",
    )
    fds = tmp_path / "4242" / "fd"
    fds.mkdir(parents=True)
    os.symlink("pipe:[9]", fds / "3")
    os.symlink("socket:[1111]", fds / "4")
    real_iterdir, real_readlink = Path.iterdir, os.readlink

    def readlink(path: Any) -> str:
        if Path(path) == fds / "3":
            raise FileNotFoundError(path)  # closed between listing and readlink
        return real_readlink(path)

    # List fd 3 before fd 4, whatever order the filesystem returns.
    monkeypatch.setattr(Path, "iterdir", lambda self: iter(sorted(real_iterdir(self))))
    monkeypatch.setattr(wrap_mod.os, "readlink", readlink)

    assert wrap_mod._pids_from_proc(8787, tmp_path) == {4242}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12345", 12345),
        (" 42 ", 42),
        ("\u0661\u0662", None),
        ("1" * 5000, None),
        ("-1", None),
        ("", None),
    ],
    ids=["plain", "padded", "non-ascii-digits", "huge", "negative", "empty"],
)
def test_parse_pid_fails_closed(text: str, expected: int | None) -> None:
    assert wrap_mod._parse_pid(text) == expected
    assert wrap_mod._health_pid(text) == expected


def test_listening_pids_runs_netstat_from_the_windows_system_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A netstat.exe in the project directory must never be the one that runs."""
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> Any:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setitem(sys.modules, "psutil", None)  # force the netstat branch
    monkeypatch.setattr(wrap_mod, "run", run)
    monkeypatch.setattr(wrap_mod.sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))

    assert wrap_mod._listening_pids(8787) == set()
    assert commands[0][0] == str(tmp_path / "Windows" / "System32" / "netstat.exe")


def test_pids_from_lsof_reads_probed_ipv4_listeners() -> None:
    output = (
        "p4242\nf7\ntIPv4\nn127.0.0.1:8787\np555\nf3\ntIPv6\nn[::1]:8787\n"
        "p999\nf4\ntIPv4\nn*:8787\np" + "1" * 5000 + "\nf5\ntIPv4\nn*:8787\n"
    )
    assert wrap_mod._pids_from_lsof(output, 8787) == {4242, 999}


def _listen(host: str, port: int = 0) -> tuple[subprocess.Popen[str], int]:
    """A child process listening on ``host``:``port``; returns it and the port."""
    family = "socket.AF_INET6" if ":" in host else "socket.AF_INET"
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import socket, sys, time\n"
            f"s = socket.socket({family})\n"
            f"try:\n    s.bind(({host!r}, {port})); s.listen()\n"
            "except OSError:\n    print(-1, flush=True); sys.exit()\n"
            "print(s.getsockname()[1], flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout is not None
    return child, int(child.stdout.readline())


def test_only_the_listener_the_probe_reaches_is_confirmed() -> None:
    """An IPv6-only server sharing the port with a 127.0.0.1 listener is not the proxy."""
    children: list[subprocess.Popen[str]] = []
    try:
        for _ in range(5):
            ipv6, port = _listen("::1")
            children.append(ipv6)
            if port == -1:
                pytest.skip("no IPv6 loopback")
            ipv4, ipv4_port = _listen("127.0.0.1", port)
            children.append(ipv4)
            if ipv4_port == port:
                break
        else:
            pytest.skip("could not bind one port on both loopbacks")
        listeners = wrap_mod._listening_pids(port)
        if listeners is None:
            pytest.skip("no psutil, lsof, ss or netstat to list listeners")
        assert ipv4.pid in listeners
        assert ipv6.pid not in listeners
        assert wrap_mod._is_headroom_proxy_pid(ipv6.pid, port) is False
        assert wrap_mod._is_headroom_proxy_pid(ipv4.pid, port) is True
    finally:
        for child in children:
            child.kill()
            child.wait()


def test_kill_proxy_by_pid_rechecks_the_pid_before_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the PID stops being the listener after SIGTERM, it is not SIGKILLed."""
    calls = _record_signals(monkeypatch)
    monkeypatch.setattr(wrap_mod.sys, "platform", "linux")
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda port: True)
    answers = iter([True, False])
    monkeypatch.setattr(wrap_mod, "_is_headroom_proxy_pid", lambda pid, port: next(answers))

    assert wrap_mod._kill_proxy_by_pid(4242, 8787) is False
    assert calls == [("kill", 4242)]


def test_stop_local_proxy_for_unwrap_ignores_unconfirmed_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _record_signals(monkeypatch)
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda port: True)
    monkeypatch.setattr(wrap_mod, "_query_proxy_config", lambda port: {"pid": -1})

    assert wrap_mod._stop_local_proxy_for_unwrap(8787) == "failed"
    assert calls == []


@pytest.mark.parametrize("body", [b"[]", b'"ok"', b"1", b"null"])
def test_query_proxy_config_non_dict_health_is_unidentified(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    import io

    from headroom.providers.copilot import wrap as copilot_wrap

    monkeypatch.setattr(
        copilot_wrap.urllib.request,
        "urlopen",
        lambda url, timeout=2: io.BytesIO(body),
    )
    assert wrap_mod._query_proxy_config(8787) is None


def test_kill_proxy_by_pid_positive_control_signals_the_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The process really listening on the port is the one that gets stopped."""
    listener = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import socket, time\n"
            "s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen()\n"
            "print(s.getsockname()[1], flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert listener.stdout is not None
        port = int(listener.stdout.readline())
        if wrap_mod._listening_pids(port) is None:
            pytest.skip("no psutil, lsof, ss or netstat to list listeners")
        calls = _record_signals(monkeypatch)
        assert wrap_mod._kill_proxy_by_pid(listener.pid, port) is True
        assert calls[0] in (
            ("kill", listener.pid),
            ("run", ["taskkill", "/F", "/T", "/PID", str(listener.pid)]),
        )
    finally:
        monkeypatch.undo()
        listener.kill()
        listener.wait()


def test_unwrap_codex_is_safe_noop_with_explicit_codex_home(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "explicit-codex-home"))

    result = runner.invoke(main, ["unwrap", "codex"])
    assert result.exit_code == 0, result.output
    assert "Nothing to undo" in result.output
    assert "Warning:" not in result.output
    assert not (tmp_path / ".codex" / "config.toml").exists()


def test_unwrap_codex_removes_headroom_only_config_file(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)

    wrap_result = runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])
    assert wrap_result.exit_code == 0, wrap_result.output

    config_file = tmp_path / ".codex" / "config.toml"
    assert config_file.exists()

    unwrap_result = runner.invoke(main, ["unwrap", "codex"])
    assert unwrap_result.exit_code == 0, unwrap_result.output
    assert not config_file.exists()


def test_unwrap_codex_preserves_unrelated_sections(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    # A config with an MCP server the user configured by hand.
    original = '[mcp_servers.local_thing]\ncommand = "/usr/local/bin/thing"\nargs = ["--serve"]\n'
    config_file.write_text(original, encoding="utf-8")

    runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])

    result = runner.invoke(main, ["unwrap", "codex"])
    assert result.exit_code == 0, result.output
    restored = config_file.read_text(encoding="utf-8")
    assert restored == original


def test_unwrap_codex_removes_init_provider_routing(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`headroom init -g codex` routing must be removable with `unwrap codex` (#3749).

    Without this, unwrap reported "no longer routed" while Codex stayed pinned
    to a local proxy that nothing restarts on Windows.
    """
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = 'model = "gpt-5"\n\n[mcp_servers.local_thing]\ncommand = "thing"\n'
    config_file.write_text(original, encoding="utf-8")
    init_cli._ensure_codex_provider(config_file, 8787)
    assert 'openai_base_url = "http://127.0.0.1:8787/v1"' in config_file.read_text(encoding="utf-8")

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "Nothing to undo" not in result.output
    cleaned = config_file.read_text(encoding="utf-8")
    assert "Headroom init provider" not in cleaned
    assert "openai_base_url" not in cleaned
    assert "model_providers.headroom" not in cleaned
    assert tomllib.loads(cleaned) == tomllib.loads(original)


def test_unwrap_codex_removes_init_only_config_file(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    init_cli._ensure_codex_provider(config_file, 8787)

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert not config_file.exists()


def _codex_init(config_file: Path, hooks_file: Path) -> None:
    """Everything `headroom init -g codex` writes, without starting a proxy."""
    from headroom.cli import init as init_cli

    init_cli._ensure_codex_provider(config_file, 8787)
    init_cli._ensure_codex_feature_flag(config_file)
    init_cli._ensure_codex_hooks(hooks_file, "init-user")
    # init then registers the MCP server, which lands after the [features] table.
    with config_file.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            f"\n{wrap_mod._CODEX_MCP_MARKER}\n[mcp_servers.headroom]\n"
            f'command = "headroom"\nargs = ["mcp", "serve"]\n{wrap_mod._CODEX_MCP_END}\n'
        )


def test_unwrap_codex_removes_init_hooks_and_feature_flag(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """init's hooks keep starting a proxy on every Codex session, so unwrap
    must take them and their feature flag out along with the routing."""
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    config_file.parent.mkdir(parents=True)
    original = 'model = "gpt-5"\n\n[mcp_servers.local_thing]\ncommand = "thing"\n'
    config_file.write_text(original, encoding="utf-8")
    _codex_init(config_file, hooks_file)
    assert "headroom-init-codex" in hooks_file.read_text(encoding="utf-8")
    assert tomllib.loads(config_file.read_text(encoding="utf-8"))["features"]["hooks"] is True

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "Removed Headroom init hooks" in result.output
    assert not hooks_file.exists()
    cleaned = config_file.read_text(encoding="utf-8")
    assert "Headroom init features" not in cleaned
    assert "[features]" not in cleaned
    assert tomllib.loads(cleaned) == tomllib.loads(original)


def test_unwrap_codex_keeps_user_hooks_and_their_feature_flag(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    hooks_file.parent.mkdir(parents=True)
    user_hook = {"matcher": "Bash", "hooks": [{"type": "command", "command": "my-linter"}]}
    hooks_file.write_text(json.dumps({"hooks": {"PreToolUse": [user_hook]}}), encoding="utf-8")
    _codex_init(config_file, hooks_file)

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert json.loads(hooks_file.read_text(encoding="utf-8")) == {
        "hooks": {"PreToolUse": [user_hook]}
    }
    cleaned = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert cleaned["features"]["hooks"] is True
    assert "model_provider" not in cleaned
    assert "model_providers" not in cleaned


def test_unwrap_codex_keeps_user_feature_keys(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    config_file.parent.mkdir(parents=True)
    original = 'model = "gpt-5"\n\n[features]\nweb_search = true\n'
    config_file.write_text(original, encoding="utf-8")
    _codex_init(config_file, hooks_file)

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert tomllib.loads(config_file.read_text(encoding="utf-8")) == tomllib.loads(original)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (None, False),
        ("{not json", True),
        ("[]", True),
        ('{"hooks": {}}', False),
        ('{"hooks": {"PreToolUse": []}}', False),
        ('{"hooks": {"PreToolUse": [{"hooks": []}]}}', True),
        ('{"hooks": [{"command": "mine"}]}', True),
    ],
)
def test_hooks_file_has_hooks_keeps_flag_when_unsure(
    tmp_path: Path, content: str | None, expected: bool
) -> None:
    """An unreadable or unexpected hooks.json counts as still in use, so unwrap
    keeps the feature flag rather than silently disabling the user's hooks."""
    hooks_file = tmp_path / "hooks.json"
    if content is not None:
        hooks_file.write_text(content, encoding="utf-8")

    assert wrap_mod._hooks_file_has_hooks(hooks_file) is expected


def test_remove_codex_managed_hooks_leaves_invalid_json_alone(tmp_path: Path) -> None:
    hooks_file = tmp_path / "hooks.json"
    hooks_file.write_text("{not json", encoding="utf-8")

    assert wrap_mod._remove_codex_managed_hooks(hooks_file) is False
    assert hooks_file.read_text(encoding="utf-8") == "{not json"


def test_unwrap_codex_cleans_hooks_left_by_earlier_unwrap(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Configs unwrapped before this fix still carry init's hooks and feature
    flag with no routing block; a second unwrap must clean them up."""
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    config_file.parent.mkdir(parents=True)
    original = 'model = "gpt-5"\n'
    config_file.write_text(original, encoding="utf-8")
    init_cli._ensure_codex_feature_flag(config_file)
    init_cli._ensure_codex_hooks(hooks_file, "init-user")
    assert "Headroom init provider" not in config_file.read_text(encoding="utf-8")
    assert "Headroom init features" in config_file.read_text(encoding="utf-8")

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "Nothing to undo" not in result.output
    assert not hooks_file.exists()
    assert tomllib.loads(config_file.read_text(encoding="utf-8")) == tomllib.loads(original)


def test_unwrap_codex_feature_only_remnant_keeps_user_loopback_url(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With only init's features block left, unwrap removes that block and
    nothing else: a root loopback URL the user set for another local service
    is not Headroom's routing."""
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = 'model = "gpt-5"\nopenai_base_url = "http://127.0.0.1:11434/v1"\n'
    config_file.write_text(original, encoding="utf-8")
    init_cli._ensure_codex_feature_flag(config_file)

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert tomllib.loads(config_file.read_text(encoding="utf-8")) == tomllib.loads(original)


@pytest.mark.parametrize("quotes", ['"""', "'''"])
@pytest.mark.parametrize("routed", [False, True])
def test_unwrap_codex_keeps_features_text_inside_multiline_string(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    quotes: str,
    routed: bool,
) -> None:
    """A `[features]` line inside a multiline string is the user's text, not an
    empty table header, so unwrap must not remove it."""
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = (
        f"developer_instructions = {quotes}\n"
        "Use these sections:\n[features]\n[examples]\n\n[features]\n\n[notes]\n"
        f"{quotes}\n"
    )
    config_file.write_text(original, encoding="utf-8")
    if routed:
        init_cli._ensure_codex_provider(config_file, 8787)
    # Written out rather than via init, to pin the real table after the string.
    with config_file.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"\n[features]\n\n{init_cli._codex_feature_block()}\n")
    assert tomllib.loads(config_file.read_text(encoding="utf-8"))["features"]["hooks"] is True

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert tomllib.loads(config_file.read_text(encoding="utf-8")) == tomllib.loads(original)


@pytest.mark.parametrize("flag", ["hooks = true", "codex_hooks = true"])
def test_unwrap_codex_keeps_settings_written_inside_the_features_markers(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: str
) -> None:
    """Codex's TOML writer keeps a trailing comment last, so keys and tables it
    adds later land before init's end marker. Only init's flag is Headroom's."""
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        'model = "gpt-5"\n\n[features]\n\n'
        f"{init_cli._CODEX_FEATURE_MARKER_START}\n{flag}\nweb_search_request = true\n\n"
        '[projects."C:/x"]\ntrust_level = "trusted"\nhooks = true\n'
        f"{init_cli._CODEX_FEATURE_MARKER_END}\n",
        encoding="utf-8",
    )

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    cleaned = config_file.read_text(encoding="utf-8")
    assert "Headroom init features" not in cleaned
    assert tomllib.loads(cleaned) == {
        "model": "gpt-5",
        "features": {"web_search_request": True},
        "projects": {"C:/x": {"trust_level": "trusted", "hooks": True}},
    }


def _unwrapped(runner: CliRunner, config_file: Path) -> dict:
    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])
    assert result.exit_code == 0, result.output
    cleaned = config_file.read_text(encoding="utf-8")
    assert "Headroom" not in cleaned
    return tomllib.loads(cleaned)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # A new root key goes after the last root key, inside init's provider block.
        ('/v1"\n\n[model_providers.headroom]', '/v1"\n{key}\n\n[model_providers.headroom]'),
        # A new table goes before the trailing comment, init's MCP end marker.
        (f"\n{wrap_mod._CODEX_MCP_END}", f"\n{{table}}\n{wrap_mod._CODEX_MCP_END}"),
    ],
)
def test_unwrap_codex_keeps_settings_codex_added_inside_init_blocks(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, before: str, after: str
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = 'approval_policy = "never"\n\n[tui]\nx = 1\n'
    config_file.write_text(original, encoding="utf-8")
    _codex_init(config_file, tmp_path / ".codex" / "hooks.json")
    key = 'notify = [\n  "a",\n  "b",\n]\nmodel = "gpt-5"'
    table = '[projects."/home/me/x"]\ntrust_level = "trusted"'
    content = config_file.read_text(encoding="utf-8")
    assert content.count(before) == 1
    config_file.write_text(
        content.replace(before, after.format(key=key, table=table)), encoding="utf-8"
    )
    added = tomllib.loads(key if "{key}" in after else table)

    assert _unwrapped(runner, config_file) == {**tomllib.loads(original), **added}


def test_unwrap_codex_keeps_dotted_feature_flag_for_user_hooks(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With dotted feature keys, init's flag sits inside its provider block."""
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    config_file.parent.mkdir(parents=True)
    config_file.write_text("features.web_search = true\n\n[tui]\nx = 1\n", encoding="utf-8")
    hooks_file.write_text(
        '{"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "mine"}]}]}}',
        encoding="utf-8",
    )
    _codex_init(config_file, hooks_file)

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert tomllib.loads(config_file.read_text(encoding="utf-8")) == {
        "features": {"web_search": True, "hooks": True},
        "tui": {"x": 1},
    }


def test_unwrap_codex_keeps_user_loopback_url_next_to_headroom_mcp(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An MCP install does not route Codex, so a local URL is the user's."""
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = 'openai_base_url = "http://127.0.0.1:11434/v1"\n'
    config_file.write_text(
        f"{original}\n{wrap_mod._CODEX_MCP_MARKER}\n[mcp_servers.headroom]\n"
        f'command = "headroom"\n{wrap_mod._CODEX_MCP_END}\n',
        encoding="utf-8",
    )

    assert _unwrapped(runner, config_file) == tomllib.loads(original)


def test_init_then_unwrap_codex_leaves_multiline_strings_alone(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    text = '[features]\nopenai_base_url = "http://127.0.0.1:8787/v1"\n[x]\n'
    config_file.write_text(f"developer_instructions = '''\n{text}'''\n", encoding="utf-8")
    _codex_init(config_file, tmp_path / ".codex" / "hooks.json")
    routed = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert routed["developer_instructions"] == text
    assert routed["model_provider"] == "headroom"
    assert routed["features"] == {"hooks": True}

    assert _unwrapped(runner, config_file) == {"developer_instructions": text}


@pytest.mark.parametrize(
    ("broken", "after"),
    [
        ('notify = ["a", "b"', ""),
        ('x = """abc', ""),
        # Something after the block closes the value, so the block looks like its text.
        ('notify = ["a"', "\n]\n"),
        ('x = """abc', '\ny = """def\n'),
        ('x = """abc', '\ny = """\ndef\n"""\n'),
    ],
)
@pytest.mark.parametrize("snapshot", [False, True])
def test_unwrap_codex_changes_nothing_when_a_typo_hides_its_blocks(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    broken: str,
    after: str,
    snapshot: bool,
) -> None:
    """Codex cannot load such a file either, so ask for a fix instead of guessing."""
    _set_test_home(monkeypatch, tmp_path)
    config_file, backup_file = wrap_mod._codex_config_paths()
    hooks_file = config_file.parent / "hooks.json"
    config_file.parent.mkdir(parents=True)
    _codex_init(config_file, hooks_file)
    routed = config_file.read_text(encoding="utf-8")
    source = backup_file if snapshot else config_file
    source.write_text(f'model = "gpt-5"\n{broken}\n{routed}{after}', encoding="utf-8")
    before = {path: path.read_bytes() for path in config_file.parent.iterdir()}

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 1, result.output
    assert "inside the value that starts on line 2," in " ".join(result.output.split())
    assert "no longer routed" not in result.output
    assert {path: path.read_bytes() for path in config_file.parent.iterdir()} == before

    source.write_text(f'model = "gpt-5"\n{routed}', encoding="utf-8")
    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "127.0.0.1" not in config_file.read_text(encoding="utf-8")
    assert not hooks_file.exists()


@pytest.mark.parametrize(
    "marker",
    [
        "# --- Headroom init features ---",
        "# --- Headroom MCP server ---",
        "# --- Headroom MCP server: serena ---",
    ],
)
def test_unwrap_codex_changes_nothing_when_a_typo_hides_one_block(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, marker: str
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    _codex_init(config_file, tmp_path / ".codex" / "hooks.json")
    content = config_file.read_text(encoding="utf-8") + (
        "\n# --- Headroom MCP server: serena ---\n[mcp_servers.serena]\n"
        'command = "serena"\n# --- end Headroom MCP server: serena ---\n'
    )
    assert content.count(f"{marker}\n") == 1
    before, after = content.split(f"{marker}\n")
    config_file.write_text(f'{before}typo = ["a"\n{marker}\n{after}', encoding="utf-8")
    files = {path: path.read_bytes() for path in config_file.parent.iterdir()}

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 1, result.output
    line = before.count("\n") + 1
    assert f"inside the value that starts on line {line}," in " ".join(result.output.split())
    assert {path: path.read_bytes() for path in config_file.parent.iterdir()} == files


def test_unwrap_codex_keeps_hooks_when_the_config_cannot_be_read(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    hooks_file = tmp_path / ".codex" / "hooks.json"
    (tmp_path / ".codex" / "config.toml").mkdir(parents=True)
    init_cli._ensure_codex_hooks(hooks_file, "init-user")
    before = hooks_file.read_bytes()

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 1
    assert "could not unwrap Codex config" in result.output
    assert hooks_file.read_bytes() == before


@pytest.mark.parametrize("snapshot", [False, True])
def test_unwrap_codex_cleans_a_config_saved_with_a_byte_order_mark(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, snapshot: bool
) -> None:
    """The mark sits on the first line, right in front of init's start marker."""
    _set_test_home(monkeypatch, tmp_path)
    config_file, backup_file = wrap_mod._codex_config_paths()
    hooks_file = config_file.parent / "hooks.json"
    config_file.parent.mkdir(parents=True)
    _codex_init(config_file, hooks_file)
    content = config_file.read_text(encoding="utf-8")
    assert content.startswith("# --- Headroom init provider ---\n")
    if snapshot:
        # wrap never snapshots a config that has the MCP block.
        content = content.partition(wrap_mod._CODEX_MCP_MARKER)[0]
    source = backup_file if snapshot else config_file
    source.write_text(f'{content}\n[tui]\ntheme = "dark"\n', encoding="utf-8-sig")

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert not hooks_file.exists()
    assert tomllib.loads(config_file.read_text(encoding="utf-8")) == {"tui": {"theme": "dark"}}


# An empty typo is a file that parses.
@pytest.mark.parametrize("typo", ["", "invalid = @", 'late = ["a"'])
def test_unwrap_codex_cleans_around_a_typo_that_hides_nothing(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, typo: str
) -> None:
    """A syntax error elsewhere does not turn text in a closed string into settings."""
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    _codex_init(config_file, tmp_path / ".codex" / "hooks.json")
    content = config_file.read_text(encoding="utf-8")
    text = (
        'Route like this:\nmodel_provider = "openai"\n[model_providers.headroom]\n'
        'base_url = "http://127.0.0.1:9999/v1"\n'
    )
    instructions = f"developer_instructions = '''\n{text}'''\n"
    table = "\n[model_providers.headroom]\n"
    assert content.count(table) == 1
    config_file.write_text(
        content.replace(table, f"{instructions}{table}") + f"\n[tui]\n{typo}\n", encoding="utf-8"
    )

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    cleaned = config_file.read_text(encoding="utf-8")
    assert instructions in cleaned
    assert cleaned.endswith(f"{typo}\n")
    assert "127.0.0.1:8787" not in cleaned
    assert 'model_provider = "headroom"' not in cleaned
    assert "mcp_servers" not in cleaned


def test_unwrap_codex_removes_duplicate_routing_next_to_headroom_mcp(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A crashed older wrap can leave its routing keys twice, which does not parse."""
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    routing = 'model_provider = "headroom"\nopenai_base_url = "http://127.0.0.1:8787/v1"\n'
    mcp = (
        f"\n{wrap_mod._CODEX_MCP_MARKER}\n[mcp_servers.headroom]\n"
        f'command = "headroom"\n{wrap_mod._CODEX_MCP_END}\n'
    )
    for copies in (1, 2):
        config_file.write_text(f'model = "gpt-5"\n{routing * copies}{mcp}', encoding="utf-8")
        assert _unwrapped(runner, config_file) == {"model": "gpt-5"}


def test_unwrap_codex_drops_the_provider_note_behind_an_added_table(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = '[model_providers.headroom]\nname = "Mine"\nbase_url = "https://a.example/v1"\n'
    config_file.write_text(original, encoding="utf-8")
    init_cli._ensure_codex_provider(config_file, 8787)
    note = f"\n{init_cli._CODEX_PROVIDER_SNAPSHOT_PREFIX}"
    content = config_file.read_text(encoding="utf-8")
    assert content.count(note) == 1
    added = '[model_providers.foo]\nname = "Foo"\n'
    config_file.write_text(content.replace(note, f"\n{added}{note}"), encoding="utf-8")

    providers = _unwrapped(runner, config_file)["model_providers"]
    assert providers == tomllib.loads(original + added)["model_providers"]


def test_unwrap_codex_ignores_markers_quoted_in_a_string(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = (
        f"notes = '''\n{init_cli._CODEX_PROVIDER_MARKER_START}\nx\n"
        f"{init_cli._CODEX_PROVIDER_MARKER_END}\n'''\n"
        'openai_base_url = "http://127.0.0.1:11434/v1"\n'
    )
    config_file.write_text(original, encoding="utf-8")

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert config_file.read_text(encoding="utf-8") == original


def test_unwrap_codex_removes_a_marker_without_its_partner(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        f'model = "gpt-5"\n{init_cli._CODEX_PROVIDER_MARKER_START}\n[tui]\nx = 1\n',
        encoding="utf-8",
    )

    assert _unwrapped(runner, config_file) == {"model": "gpt-5", "tui": {"x": 1}}


def test_unwrap_codex_that_only_removes_hooks_does_not_report_nothing_to_undo(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    hooks_file = tmp_path / ".codex" / "hooks.json"
    init_cli._ensure_codex_hooks(hooks_file, "init-user")

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "Removed Headroom init hooks" in result.output
    assert "found no Headroom wrap markers" not in result.output
    assert not hooks_file.exists()


def test_unwrap_codex_removes_flag_when_its_end_marker_is_gone(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Removing the MCP table after the flag takes its leading comment, init's
    features end marker, along."""
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        f'model = "gpt-5"\n\n[features]\n\n{init_cli._CODEX_FEATURE_MARKER_START}\n'
        "hooks = true\nweb_search = true\n",
        encoding="utf-8",
    )

    assert _unwrapped(runner, config_file) == {"model": "gpt-5", "features": {"web_search": True}}


@pytest.mark.parametrize("content", ["{not json", "\ufeff{}"])
def test_unwrap_codex_warns_when_hooks_file_cannot_be_parsed(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    hooks_file = tmp_path / ".codex" / "hooks.json"
    hooks_file.parent.mkdir(parents=True)
    hooks_file.write_text(content, encoding="utf-8")

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "could not remove Headroom init hooks" in result.output
    assert hooks_file.read_text(encoding="utf-8") == content


@pytest.mark.parametrize("snapshot", [False, True])
def test_unwrap_codex_keeps_feature_flag_for_hooks_in_config_toml(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, snapshot: bool
) -> None:
    """Codex also reads hooks from config.toml, and those need the flag too."""
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    config_file.parent.mkdir(parents=True)
    original = '[[hooks.Stop]]\n\n[[hooks.Stop.hooks]]\ntype = "command"\ncommand = "mine"\n'
    config_file.write_text(original, encoding="utf-8")
    init_cli._ensure_codex_provider(config_file, 8787)
    init_cli._ensure_codex_feature_flag(config_file)
    init_cli._ensure_codex_hooks(hooks_file, "init-user")
    if snapshot:
        runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])
        assert wrap_mod._codex_config_paths()[1].exists()

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert not hooks_file.exists()
    assert tomllib.loads(config_file.read_text(encoding="utf-8")) == {
        **tomllib.loads(original),
        "features": {"hooks": True},
    }


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("", False),
        ("[hooks]\nStop = []\n", False),
        ('[hooks.state."a"]\ntrusted_hash = "x"\n', False),
        ("[[hooks.Stop]]\n", True),
        ("not toml [", True),
    ],
)
def test_codex_config_defines_hooks(content: str, expected: bool) -> None:
    assert wrap_mod._codex_config_defines_hooks(content) is expected


def test_remove_codex_managed_hooks_writes_through_a_symlinked_dotfile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """hooks.json is user scope, so a symlink into a dotfiles repo is kept, even
    when unwrap runs from the directory that holds it."""
    real = tmp_path / "dotfiles.json"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    hooks_file.parent.mkdir()
    ours = "headroom init hook ensure --profile init-user --marker headroom-init-codex"
    entries = [{"hooks": [{"type": "command", "command": c}]} for c in (ours, "mine")]
    real.write_text(json.dumps({"hooks": {"PreToolUse": entries}}), encoding="utf-8")
    try:
        hooks_file.symlink_to(real)
    except OSError as exc:
        pytest.skip(f"cannot create symlink fixture here: {exc}")
    monkeypatch.chdir(tmp_path)

    assert wrap_mod._remove_codex_managed_hooks(hooks_file) is True
    assert hooks_file.is_symlink()
    assert json.loads(real.read_text(encoding="utf-8")) == {"hooks": {"PreToolUse": entries[1:]}}

    # With only init's hook left, the target is emptied rather than the link removed.
    real.write_text(json.dumps({"hooks": {"PreToolUse": entries[:1]}}), encoding="utf-8")
    assert wrap_mod._remove_codex_managed_hooks(hooks_file) is True
    assert hooks_file.is_symlink()
    assert json.loads(real.read_text(encoding="utf-8")) == {}


def test_remove_codex_managed_hooks_only_searches_the_events_init_installs(tmp_path: Path) -> None:
    hooks_file = tmp_path / "hooks.json"
    ours = "headroom init hook ensure --profile init-user --marker headroom-init-codex"
    entry = {"hooks": [{"type": "command", "command": ours}]}
    hooks_file.write_text(
        json.dumps({"hooks": {"SessionStart": [entry], "Stop": [entry]}}), encoding="utf-8"
    )

    assert wrap_mod._remove_codex_managed_hooks(hooks_file) is True
    assert json.loads(hooks_file.read_text(encoding="utf-8")) == {"hooks": {"Stop": [entry]}}


def test_remove_codex_managed_hooks_leaves_empty_events_alone(tmp_path: Path) -> None:
    hooks_file = tmp_path / "hooks.json"
    content = '{"hooks": {"PreToolUse": [], "Stop": []}}'
    hooks_file.write_text(content, encoding="utf-8")

    assert wrap_mod._remove_codex_managed_hooks(hooks_file) is False
    assert hooks_file.read_text(encoding="utf-8") == content


def test_unwrap_codex_removes_routing_when_hooks_file_cannot_be_written(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    config_file.parent.mkdir(parents=True)
    config_file.write_text('model = "gpt-5"\n', encoding="utf-8")
    _codex_init(config_file, hooks_file)

    def deny(path: Path) -> bool:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(wrap_mod, "_remove_codex_managed_hooks", deny)

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "could not remove Headroom init hooks" in result.output
    cleaned = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert "openai_base_url" not in cleaned
    assert "model_provider" not in cleaned


def test_unwrap_codex_feature_only_snapshot_keeps_user_loopback_url(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = 'model = "gpt-5"\nopenai_base_url = "http://127.0.0.1:11434/v1"\n'
    config_file.write_text(original, encoding="utf-8")
    init_cli._ensure_codex_feature_flag(config_file)
    runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])
    assert wrap_mod._codex_config_paths()[1].exists()

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "Restored prior" in result.output
    assert tomllib.loads(config_file.read_text(encoding="utf-8")) == tomllib.loads(original)


def test_unwrap_codex_keeps_user_hooks_that_mention_the_marker(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only init's own `init hook ensure --marker headroom-init-codex` command
    is Headroom's; user hooks whose command merely contains the text stay."""
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    stop_hook = {
        "hooks": [{"type": "command", "command": "/usr/local/bin/headroom-init-codex-cleanup"}]
    }
    pre_hook = {
        "matcher": "Bash",
        "hooks": [{"type": "command", "command": "audit --tag headroom-init-codex-extra"}],
    }
    _codex_init(config_file, hooks_file)
    # Added after init: init's own dedupe would otherwise drop them first.
    payload = json.loads(hooks_file.read_text(encoding="utf-8"))
    payload["hooks"]["Stop"] = [stop_hook]
    payload["hooks"]["PreToolUse"].append(pre_hook)
    hooks_file.write_text(json.dumps(payload), encoding="utf-8")

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "Removed Headroom init hooks" in result.output
    assert json.loads(hooks_file.read_text(encoding="utf-8")) == {
        "hooks": {"Stop": [stop_hook], "PreToolUse": [pre_hook]}
    }


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("headroom init hook ensure --profile init-user --marker headroom-init-codex", True),
        ('"C:/Program Files/headroom.exe" init hook ensure --marker headroom-init-codex', True),
        ("headroom init hook ensure --marker headroom-init-codex-extra", False),
        ("headroom init hook ensure --marker headroom-init-claude", False),
        ("my-tool --marker headroom-init-codex", False),
        ("/usr/local/bin/headroom-init-codex-cleanup", False),
        # Quoting init never writes: someone edited the command.
        ("headroom init hook ensure --marker 'headroom-init-codex'", False),
        ("/opt/my\\ apps/headroom init hook ensure --marker headroom-init-codex", False),
        # Every launcher and quoting style init has written.
        (
            "'/opt/my apps/headroom' init hook ensure --profile init-user"
            " --marker headroom-init-codex",
            True,
        ),
        (
            r"C:\Users\O'Brien\Scripts\headroom.EXE init hook ensure --profile init-user"
            " --marker headroom-init-codex",
            True,
        ),
        (
            r'"C:\Program Files\py\python.exe" -m headroom.cli init hook ensure'
            " --profile init-user --marker headroom-init-codex",
            True,
        ),
        (
            "/usr/bin/python3.12 -P -m headroom.cli init hook ensure --profile init-user"
            " --marker headroom-init-codex",
            True,
        ),
        # The invocation quoted, passed as arguments, or part of a longer command.
        ('echo "init hook ensure --marker headroom-init-codex was invoked"', False),
        ('echo "headroom init hook ensure --marker headroom-init-codex"', False),
        ("echo headroom init hook ensure --marker headroom-init-codex", False),
        ("echo init hook ensure --marker headroom-init-codex", False),
        ("headroom init hook ensure --marker headroom-init-codex && my-tool", False),
        ("my-tool; headroom init hook ensure --marker headroom-init-codex", False),
        # Shell syntax touching the launcher path, so it splits as one word.
        ("echo;/usr/bin/headroom init hook ensure --marker headroom-init-codex", False),
        ("audit&&/usr/bin/headroom init hook ensure --marker headroom-init-codex", False),
        ("/bin/audit||/usr/bin/headroom init hook ensure --marker headroom-init-codex", False),
        ("/bin/audit|/usr/bin/headroom init hook ensure --marker headroom-init-codex", False),
        ("/bin/audit&/usr/bin/headroom init hook ensure --marker headroom-init-codex", False),
        ("(/usr/bin/headroom init hook ensure --marker headroom-init-codex)", False),
        ("$(audit)/headroom init hook ensure --marker headroom-init-codex", False),
        ('"$(audit)/headroom" init hook ensure --marker headroom-init-codex', False),
        ('"`audit`/headroom" init hook ensure --marker headroom-init-codex', False),
        ("{audit,/usr/bin/headroom} init hook ensure --marker headroom-init-codex", False),
        ("FOO=/usr/bin/headroom init hook ensure --marker headroom-init-codex", False),
        (
            "audit;/usr/bin/python3 -P -m headroom.cli init hook ensure"
            " --marker headroom-init-codex",
            False,
        ),
        (r"C:\audit.exe&C:\headroom.exe init hook ensure --marker headroom-init-codex", False),
        (r"C:\audit.exe;C:\headroom.exe init hook ensure --marker headroom-init-codex", False),
        # cmd runs audit.bat here.
        (r"C:\audit.bat(C:\headroom.exe init hook ensure --marker headroom-init-codex", False),
        (
            r'"C:\my apps\a.exe"&C:\headroom.exe init hook ensure --marker headroom-init-codex',
            False,
        ),
        (r'"C:\$(audit) x\headroom.exe" init hook ensure --marker headroom-init-codex', False),
        # The same in the profile, which can be any single word.
        ("headroom init hook ensure --profile x;my-tool --marker headroom-init-codex", False),
        ("headroom init hook ensure --profile x>log --marker headroom-init-codex", False),
        ("headroom init hook ensure --profile $(audit) --marker headroom-init-codex", False),
        (r"C:\headroom.exe init hook ensure --profile x&audit --marker headroom-init-codex", False),
        # cmd splits arguments at these, which POSIX quoting leaves bare.
        ("C:/audit.bat,C:/headroom.exe init hook ensure --marker headroom-init-codex", False),
        ("C:/audit.bat=C:/headroom.exe init hook ensure --marker headroom-init-codex", False),
        ("audit,C:/headroom.exe init hook ensure --marker headroom-init-codex", False),
        ("=C:/audit.bat,C:/headroom.exe init hook ensure --marker headroom-init-codex", False),
        ("/opt/a=b,c/headroom init hook ensure --marker headroom-init-codex", True),
        # A leading backslash is a POSIX escape, not a Windows path.
        (r"\audit/headroom init hook ensure --marker headroom-init-codex", False),
        # Line breaks separate commands too.
        ("headroom\ninit hook ensure --marker headroom-init-codex", False),
        ("headroom init hook ensure --marker headroom-init-codex\nmy-tool", False),
        # The same characters quoted by init are part of a path.
        ("'/opt/R&D;x/headroom' init hook ensure --marker headroom-init-codex", True),
        (r'"C:\R&D apps\headroom.exe" init hook ensure --marker headroom-init-codex', True),
        (
            r'"C:\Program Files (x86)\headroom.exe" init hook ensure --marker headroom-init-codex',
            True,
        ),
        (r"\\srv\share\headroom.exe init hook ensure --marker headroom-init-codex", True),
        ("//srv/user$/a~1/headroom.EXE init hook ensure --marker headroom-init-codex", True),
        ('"//srv/my share/headroom.EXE" init hook ensure --marker headroom-init-codex', True),
        # A user's own wrapper around the same arguments.
        (
            "python_audit -P -m headroom.cli init hook ensure --profile init-user"
            " --marker headroom-init-codex",
            False,
        ),
        ("python3.audit -m headroom.cli init hook ensure --marker headroom-init-codex", False),
        ("headroom-audit init hook ensure --marker headroom-init-codex", False),
        ("echo 'unbalanced init hook ensure --marker headroom-init-codex", False),
        ("", False),
    ],
)
def test_is_codex_init_hook_command(command: str, expected: bool) -> None:
    assert wrap_mod._is_codex_init_hook_command(command) is expected


@pytest.mark.parametrize(
    "launcher",
    [
        ["/opt/my apps/bin/headroom"],
        ["/opt/my apps/bin/python3", "-P", "-m", "headroom.cli"],
        # Free-threaded and debug builds carry an ABI suffix.
        ["/usr/bin/python3.13t", "-P", "-m", "headroom.cli"],
        ["/usr/bin/python3.13td", "-P", "-m", "headroom.cli"],
        ["C:\\my apps\\headroom.EXE"],
        ["C:\\Users\\O'Brien\\headroom.EXE"],
        ["C:/Python313/python3.13t.exe", "-P", "-m", "headroom.cli"],
        ["C:/Python313/pythonw.exe", "-P", "-m", "headroom.cli"],
        ["C:/Python313/pythonw3.13t.exe", "-P", "-m", "headroom.cli"],
        ["C:/Python313/python_d.exe", "-P", "-m", "headroom.cli"],
    ],
)
def test_is_codex_init_hook_command_matches_what_init_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, launcher: list[str]
) -> None:
    from headroom.cli import init as init_cli

    # Quote as init does on the launcher's own platform, whichever runs the test.
    quote = subprocess.list2cmdline if launcher[0].startswith("C:") else shlex.join
    hooks_file = tmp_path / "hooks.json"
    # Undone before the removal, which must not rely on finding the same launcher.
    with monkeypatch.context() as patched:
        patched.setattr(init_cli, "_command_string", quote)
        patched.setattr(init_cli, "resolve_headroom_command", lambda: launcher)
        init_cli._ensure_codex_hooks(hooks_file, "init-user")

    assert wrap_mod._remove_codex_managed_hooks(hooks_file) is True
    assert not hooks_file.exists()


@pytest.mark.parametrize(
    "executable", ["/opt/local/bin/python3.12_local", "C:\\my apps\\python3.12_local.exe"]
)
def test_is_codex_init_hook_command_matches_a_renamed_running_interpreter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, executable: str
) -> None:
    """init falls back to `sys.executable`, whatever it is called. Only that exact
    path matches; another program with an unusual name is the user's."""
    from headroom.cli import init as init_cli

    launcher = [executable, "-P", "-m", "headroom.cli"]
    hooks_file = tmp_path / "hooks.json"
    with monkeypatch.context() as patched:
        patched.setattr(init_cli, "resolve_headroom_command", lambda: launcher)
        init_cli._ensure_codex_hooks(hooks_file, "init-user")
    assert wrap_mod._remove_codex_managed_hooks(hooks_file) is False

    monkeypatch.setattr(sys, "executable", executable)

    assert wrap_mod._remove_codex_managed_hooks(hooks_file) is True
    assert not hooks_file.exists()


@pytest.mark.parametrize(
    "command",
    [
        'echo "init hook ensure --marker headroom-init-codex was invoked"',
        "echo;/usr/bin/headroom init hook ensure --marker headroom-init-codex",
        "audit&&/usr/bin/headroom init hook ensure --marker headroom-init-codex",
    ],
)
def test_unwrap_codex_keeps_user_hook_that_echoes_or_chains_the_managed_command(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    """A user hook that prints or chains init's command next to the real init hook stays."""
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    user_hook = {
        "matcher": "Bash",
        "hooks": [{"type": "command", "command": command}],
    }
    _codex_init(config_file, hooks_file)
    # Added after init: init's own dedupe would otherwise drop it first.
    payload = json.loads(hooks_file.read_text(encoding="utf-8"))
    payload["hooks"]["PreToolUse"].append(user_hook)
    hooks_file.write_text(json.dumps(payload), encoding="utf-8")

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert json.loads(hooks_file.read_text(encoding="utf-8")) == {
        "hooks": {"PreToolUse": [user_hook]}
    }
    # The user's hook still needs Codex hooks switched on.
    cleaned = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert cleaned["features"]["hooks"] is True


def test_unwrap_codex_after_init_then_wrap_removes_init_routing(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """init -> persistent wrap -> unwrap: the pre-wrap snapshot holds init's
    routing, so restoring it verbatim left Codex pinned to the proxy."""
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = 'model = "gpt-5"\n\n[mcp_servers.local_thing]\ncommand = "thing"\n'
    config_file.write_text(original, encoding="utf-8")
    init_cli._ensure_codex_provider(config_file, 8787)
    runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])
    assert wrap_mod._codex_config_paths()[1].exists()

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "Restored prior" in result.output
    restored = config_file.read_text(encoding="utf-8")
    assert "Headroom init provider" not in restored
    assert "127.0.0.1:8787" not in restored
    assert tomllib.loads(restored) == tomllib.loads(original)


def test_unwrap_codex_after_full_init_then_wrap_removes_hooks_and_feature_flag(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The pre-wrap snapshot holds init's features block too; restoring it must
    not bring the hooks flag back once init's hooks are gone."""
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    hooks_file = tmp_path / ".codex" / "hooks.json"
    config_file.parent.mkdir(parents=True)
    original = 'model = "gpt-5"\n'
    config_file.write_text(original, encoding="utf-8")
    # No Headroom MCP block here: wrap only snapshots a config without its markers.
    init_cli._ensure_codex_provider(config_file, 8787)
    init_cli._ensure_codex_feature_flag(config_file)
    init_cli._ensure_codex_hooks(hooks_file, "init-user")
    runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])
    assert wrap_mod._codex_config_paths()[1].exists()

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "Restored prior" in result.output
    assert not hooks_file.exists()
    restored = config_file.read_text(encoding="utf-8")
    assert "Headroom init features" not in restored
    assert "127.0.0.1:8787" not in restored


def test_unwrap_codex_keeps_snapshot_when_init_cleanup_write_fails(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed write of the init-cleaned snapshot must not consume the
    snapshot, or a retry has nothing left to restore."""
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = 'model = "gpt-5"\n\n[mcp_servers.local_thing]\ncommand = "thing"\n'
    config_file.write_text(original, encoding="utf-8")
    init_cli._ensure_codex_provider(config_file, 8787)
    runner.invoke(main, ["wrap", "codex", "--prepare-only", "--port", "8787"])
    backup_file = wrap_mod._codex_config_paths()[1]
    assert backup_file.exists()

    def failing_write(path: Path, content: str) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(wrap_mod, "_write_text", failing_write)
        failed = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert failed.exit_code != 0
    assert backup_file.exists()

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert "Restored prior" in result.output
    restored = config_file.read_text(encoding="utf-8")
    assert "127.0.0.1:8787" not in restored
    assert tomllib.loads(restored) == tomllib.loads(original)


def test_unwrap_codex_init_cleanup_keeps_profile_overrides(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Orphan cleanup is root-only: [profiles.*] routing keys are user-owned,
    even when they point at a Headroom proxy."""
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)
    original = (
        'model = "gpt-5"\n\n'
        "[profiles.work]\n"
        'model_provider = "headroom"\n'
        'openai_base_url = "http://127.0.0.1:9999/v1"\n'
    )
    config_file.write_text(original, encoding="utf-8")
    init_cli._ensure_codex_provider(config_file, 8787)

    result = runner.invoke(main, ["unwrap", "codex", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert tomllib.loads(config_file.read_text(encoding="utf-8")) == tomllib.loads(original)
    assert tomllib.loads(wrap_mod._strip_codex_headroom_blocks(original)) == tomllib.loads(original)


# ---------------------------------------------------------------------------
# Per-project savings: env_http_headers in the injected provider block
# ---------------------------------------------------------------------------


class TestCodexProjectHeaderConfig:
    """The injected provider maps X-Headroom-Project to HEADROOM_PROJECT.

    Codex's ``env_http_headers`` sends a header only when the mapped env var
    is set at Codex runtime, so `headroom wrap codex` exports
    ``HEADROOM_PROJECT`` and the proxy attributes savings per project.
    """

    def test_inject_writes_env_http_headers_mapping(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _set_test_home(monkeypatch, tmp_path)

        wrap_mod._inject_codex_provider_config(8787)

        content = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
        assert 'env_http_headers = { "X-Headroom-Project" = "HEADROOM_PROJECT" }' in content

    def test_env_http_headers_inside_provider_section(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The mapping must live inside [model_providers.headroom], before
        the closing marker, so it applies to the Headroom provider."""
        _set_test_home(monkeypatch, tmp_path)

        wrap_mod._inject_codex_provider_config(8787)

        content = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
        section_start = content.index("[model_providers.headroom]")
        mapping_pos = content.index("env_http_headers")
        end_marker_pos = content.index(wrap_mod._CODEX_END_MARKER, section_start)
        assert section_start < mapping_pos < end_marker_pos

    def test_strip_removes_block_with_env_http_headers(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """_strip_codex_headroom_blocks removes the whole injected block,
        including the new env_http_headers line, leaving user content."""
        _set_test_home(monkeypatch, tmp_path)
        config_dir = tmp_path / ".codex"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        original = '[profiles.default]\nmodel = "gpt-4o"\n'
        config_file.write_text(original, encoding="utf-8")

        wrap_mod._inject_codex_provider_config(8787)
        wrapped = config_file.read_text(encoding="utf-8")
        assert "env_http_headers" in wrapped

        cleaned = wrap_mod._strip_codex_headroom_blocks(wrapped)
        assert "env_http_headers" not in cleaned
        assert "X-Headroom-Project" not in cleaned
        assert "[model_providers.headroom]" not in cleaned
        assert 'model = "gpt-4o"' in cleaned


# ---------------------------------------------------------------------------
# Regression: codex preserves the requested port through the session-scoped runner
# ---------------------------------------------------------------------------


class TestCodexPortResolution:
    """codex() hands the requested port to the session-scoped wrap runner.

    Regression for headroom#1406 round 2 review: the codex command must keep
    the selected-port contract intact after the session-home refactor instead
    of silently dropping or rewriting the requested port before the shared
    launch path handles proxy reuse and fallback.
    """

    def test_delegates_to_session_runner(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """codex() passes the requested port through to _run_codex_wrap."""
        _set_test_home(monkeypatch, Path("/tmp/test_headroom_codex"))

        call_kw: dict = {}

        def mock_run_codex_wrap(**kwargs: object) -> None:
            call_kw.update(kwargs)

        monkeypatch.setattr(wrap_mod, "_run_codex_wrap", mock_run_codex_wrap)

        runner = CliRunner()
        result = runner.invoke(
            main,
            ["wrap", "codex", "--port", "8787", "--no-mcp", "--no-serena"],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        assert call_kw.get("port") == 8787
        assert call_kw.get("no_proxy") is False
        assert call_kw.get("prepare_only") is False


class TestCodexLaunchExportsCustomUpstream:
    """`_run_codex_wrap` must export the detected custom upstream base URL into
    the launch env so Codex emits the ``X-Headroom-Base-Url`` header. Otherwise
    the proxy falls back to api.openai.com and the user's gateway key is sent to
    the wrong host (regression of #1614)."""

    def _launch_env(self, monkeypatch, tmp_path, *, custom_upstream):
        captured: dict = {}

        monkeypatch.setattr(wrap_mod.shutil, "which", lambda name: "/usr/bin/codex")
        monkeypatch.setattr(wrap_mod, "_codex_home_dir", lambda: tmp_path)
        monkeypatch.setattr(wrap_mod, "_offer_dangling_codex_recovery", lambda active_home: None)
        monkeypatch.setattr(wrap_mod, "_prepare_codex_wrap_state", lambda **kwargs: None)
        if custom_upstream:
            (tmp_path / "config.toml").write_text(
                "\n".join(
                    (
                        'model_provider = "gateway"',
                        "[model_providers.gateway]",
                        f'base_url = "{custom_upstream}"',
                    )
                )
                + "\n",
                encoding="utf-8",
            )

        def _fake_launch(*, env, port, configure_launch, args=(), env_vars_display=(), **kwargs):
            if configure_launch is not None:
                _args, env, _display = configure_launch(port, args, env, list(env_vars_display))
            captured["env"] = env

        monkeypatch.setattr(wrap_mod, "_launch_tool", _fake_launch)

        wrap_mod._run_codex_wrap(
            port=8787,
            no_mcp=True,
            no_tokensave=True,
            serena=False,
            no_serena=True,
            code_graph=False,
            no_proxy=True,
            learn=False,
            memory=False,
            backend=None,
            anyllm_provider=None,
            region=None,
            verbose=False,
            prepare_only=False,
            codex_args=(),
        )
        return captured["env"]

    def test_custom_upstream_exported_into_launch_env(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        env = self._launch_env(monkeypatch, tmp_path, custom_upstream="https://api.freemodel.dev")
        assert env[wrap_mod._UPSTREAM_BASE_URL_ENV_VAR] == "https://api.freemodel.dev"

    def test_no_custom_upstream_leaves_env_var_unset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        env = self._launch_env(monkeypatch, tmp_path, custom_upstream=None)
        assert wrap_mod._UPSTREAM_BASE_URL_ENV_VAR not in env


@pytest.mark.parametrize("original", ["", 'model = "gpt-5"\n'])
def test_unwrap_init_snapshot_removes_unreferenced_auth_helper(monkeypatch, tmp_path, original):
    from headroom.cli import init as init_cli
    from headroom.providers.codex.install import codex_auth_helper_path

    _set_test_home(monkeypatch, tmp_path)
    config = tmp_path / ".codex/config.toml"
    config.parent.mkdir()
    config.write_text(original, encoding="utf-8")
    auth = config.with_name("auth.json")
    auth.write_text('{"OPENAI_API_KEY":"test-key"}', encoding="utf-8")
    init_cli._ensure_codex_provider(config, 8787)
    helper = codex_auth_helper_path(auth, config_path=config)
    assert helper.exists()
    backup = wrap_mod._codex_config_paths()[1]
    backup.write_text(config.read_text(encoding="utf-8"), encoding="utf-8")
    wrap_mod._restore_codex_provider_config()
    assert not helper.exists()
    assert not backup.exists()
    if original:
        assert tomllib.loads(config.read_text(encoding="utf-8")) == tomllib.loads(original)
    else:
        assert not config.exists()


@pytest.mark.parametrize("with_backup", [False, True])
def test_unwrap_preserves_adopted_provider_options(monkeypatch, tmp_path, with_backup):
    from headroom.cli import init as init_cli

    _set_test_home(monkeypatch, tmp_path)
    config = tmp_path / ".codex/config.toml"
    config.parent.mkdir()
    original = '[model_providers.headroom]\nbase_url = "http://127.0.0.1:9200/v1"\nrequest_max_retries = 7\n'
    config.write_text(original, encoding="utf-8")
    init_cli._ensure_codex_provider(config, 8787)
    init_cli._ensure_codex_provider(config, 9500)
    if with_backup:
        backup = wrap_mod._codex_config_paths()[1]
        backup.write_text(config.read_text(encoding="utf-8"), encoding="utf-8")
    wrap_mod._restore_codex_provider_config()
    assert tomllib.loads(config.read_text(encoding="utf-8")) == tomllib.loads(original)


@pytest.mark.parametrize(
    ("stateless_env", "websockets"),
    [
        ({}, "true"),
        ({"HEADROOM_STATE": "none"}, "false"),
        ({"HEADROOM_STATE": "no_content"}, "false"),
        ({"HEADROOM_STATELESS": "1"}, "false"),
        ({"HEADROOM_PREFIX_MODE": "replay"}, "false"),
        ({"HEADROOM_PRESET": "provider-zdr"}, "false"),
        ({"HEADROOM_PRESET": "gateway-stateless"}, "false"),
        ({"HEADROOM_PRESET": "laptop"}, "true"),
    ],
)
def test_stateless_mode_routes_codex_over_http(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stateless_env: dict[str, str],
    websockets: str,
) -> None:
    # The Responses WebSocket cannot answer headroom_retrieve, so it forwards
    # turns uncut; stateless mode sends Codex over HTTP, which compresses.
    _set_test_home(monkeypatch, tmp_path)
    for name in ("HEADROOM_STATE", "HEADROOM_STATELESS", "HEADROOM_PREFIX_MODE", "HEADROOM_PRESET"):
        monkeypatch.delenv(name, raising=False)
    for name, value in stateless_env.items():
        monkeypatch.setenv(name, value)
    codex_home = tmp_path / ".codex"
    codex_home.mkdir()
    monkeypatch.setattr(wrap_mod, "_project_name_from_cwd", lambda: None)
    config_file = codex_home / "config.toml"
    config_file.write_text(
        'model_provider = "company"\n\n'
        '[model_providers.company]\nbase_url = "https://api.example.test/v1"\n',
        encoding="utf-8",
    )

    args, _, _ = wrap_mod._codex_session_launch_settings(
        port=9898, codex_args=("exec", "hi"), environ=dict(os.environ)
    )
    assert f"model_providers.company.supports_websockets={websockets}" in args

    wrap_mod._inject_codex_provider_config(9898)
    provider = tomllib.loads(config_file.read_text(encoding="utf-8"))["model_providers"]["headroom"]
    assert provider["supports_websockets"] is (websockets == "true")
