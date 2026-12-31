"""Tests for the OpenAI Codex MCP registrar."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from headroom.mcp_registry.base import RegisterStatus, ServerSpec
from headroom.mcp_registry.codex import CodexRegistrar
from headroom.mcp_registry.install import build_headroom_spec

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


_RESOLVED_COMMAND = ("/usr/bin/python", "-m", "headroom.cli")
_RESOLVED_ARGS = ("-m", "headroom.cli", "mcp", "serve")


def _make_registrar(tmp_path: Path) -> CodexRegistrar:
    return CodexRegistrar(home_dir=tmp_path)


def _spec(env: dict[str, str] | None = None) -> ServerSpec:
    return ServerSpec(
        name="headroom",
        command=_RESOLVED_COMMAND[0],
        args=_RESOLVED_ARGS,
        env=env or {},
    )


def _install_spec(monkeypatch: pytest.MonkeyPatch) -> ServerSpec:
    monkeypatch.setattr(
        "headroom.mcp_registry.install.resolve_headroom_command",
        lambda: list(_RESOLVED_COMMAND),
    )
    return build_headroom_spec()


def _serena_spec() -> ServerSpec:
    return ServerSpec(
        name="serena",
        command="uvx",
        args=(
            "--from",
            "git+https://github.com/oraios/serena",
            "serena",
            "start-mcp-server",
            "--project-from-cwd",
            "--context",
            "codex",
        ),
    )


def _config_path(tmp_path: Path) -> Path:
    return tmp_path / ".codex" / "config.toml"


def _codex_home_config_path(codex_home: Path) -> Path:
    return codex_home / "config.toml"


# ----------------------------------------------------------------------
# detect()
# ----------------------------------------------------------------------


def test_detect_true_when_codex_dir_exists(tmp_path: Path) -> None:
    (tmp_path / ".codex").mkdir()
    assert _make_registrar(tmp_path).detect() is True


def test_detect_false_when_codex_dir_missing(tmp_path: Path) -> None:
    assert _make_registrar(tmp_path).detect() is False


def test_detect_true_when_codex_home_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    codex_home = tmp_path / "custom-codex-home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    assert CodexRegistrar().detect() is True


def test_register_uses_codex_home_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    codex_home = tmp_path / "custom-codex-home"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    result = CodexRegistrar().register_server(_spec())

    assert result.status == RegisterStatus.REGISTERED
    assert _codex_home_config_path(codex_home).exists()
    assert not _config_path(tmp_path).exists()
    text = _codex_home_config_path(codex_home).read_text()
    assert "[mcp_servers.headroom]" in text


# ----------------------------------------------------------------------
# get_server()
# ----------------------------------------------------------------------


def test_get_server_returns_none_when_config_missing(tmp_path: Path) -> None:
    assert _make_registrar(tmp_path).get_server("headroom") is None


def test_get_server_returns_none_when_no_table(tmp_path: Path) -> None:
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text('model = "gpt-4o"\n')
    assert _make_registrar(tmp_path).get_server("headroom") is None


def test_get_server_returns_spec_when_table_present(tmp_path: Path) -> None:
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text(
        "[mcp_servers.headroom]\n"
        f"command = {_RESOLVED_COMMAND[0]!r}\n"
        f"args = {list(_RESOLVED_ARGS)!r}\n"
        "\n"
        "[mcp_servers.headroom.env]\n"
        'HEADROOM_PROXY_URL = "http://127.0.0.1:9000"\n'
    )
    got = _make_registrar(tmp_path).get_server("headroom")
    assert got is not None
    assert got.command == _RESOLVED_COMMAND[0]
    assert got.args == _RESOLVED_ARGS
    assert got.env == {"HEADROOM_PROXY_URL": "http://127.0.0.1:9000"}


def test_get_server_robust_to_unparseable_toml(tmp_path: Path) -> None:
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text("this = is = not = valid\n")
    assert _make_registrar(tmp_path).get_server("headroom") is None


def test_register_refuses_unparseable_config(tmp_path: Path) -> None:
    """An unparseable config.toml must not be appended to (that would corrupt it
    further); refuse and leave it byte-for-byte untouched."""
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    original = "this = is = not = valid\n"
    cfg.write_text(original)

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.FAILED
    assert "not valid TOML" in result.detail
    assert cfg.read_text() == original


def test_register_refuses_non_table_mcp_servers_entry(tmp_path: Path) -> None:
    """A valid config whose mcp_servers.headroom is a non-table must not get a
    duplicate `[mcp_servers.headroom]` table appended (which tomllib rejects)."""
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    original = '[mcp_servers]\nheadroom = "not-a-table"\n'
    cfg.write_text(original)

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.FAILED
    assert "non-table" in result.detail
    # Untouched — still the original single (string) definition.
    assert cfg.read_text() == original


def test_register_refuses_non_table_mcp_servers(tmp_path: Path) -> None:
    """A non-table top-level mcp_servers is also refused, not clobbered."""
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    original = 'mcp_servers = "oops"\n'
    cfg.write_text(original)

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.FAILED
    assert cfg.read_text() == original


# ----------------------------------------------------------------------
# register_server() — happy paths
# ----------------------------------------------------------------------


def test_register_creates_config_when_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reg = _make_registrar(tmp_path)
    result = reg.register_server(_install_spec(monkeypatch))
    assert result.status == RegisterStatus.REGISTERED
    cfg = _config_path(tmp_path)
    assert cfg.exists()
    text = cfg.read_text()
    assert "# --- Headroom MCP server ---" in text
    assert "[mcp_servers.headroom]" in text
    parsed = tomllib.loads(text)
    assert parsed["mcp_servers"]["headroom"]["command"] == _RESOLVED_COMMAND[0]
    assert parsed["mcp_servers"]["headroom"]["args"] == list(_RESOLVED_ARGS)


def test_register_appends_to_existing_config_preserves_other_keys(tmp_path: Path) -> None:
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text('# user comment\nmodel = "gpt-4o"\n\n[other_section]\nvalue = 42\n')
    result = _make_registrar(tmp_path).register_server(_spec())
    assert result.status == RegisterStatus.REGISTERED
    text = cfg.read_text()
    # Existing content survived.
    assert "# user comment" in text
    assert 'model = "gpt-4o"' in text
    assert "[other_section]" in text
    # Plus our block.
    assert "[mcp_servers.headroom]" in text
    parsed = tomllib.loads(text)
    assert parsed["model"] == "gpt-4o"
    assert parsed["other_section"]["value"] == 42
    assert parsed["mcp_servers"]["headroom"]["command"] == _RESOLVED_COMMAND[0]


def test_evict_foreign_tables_ignores_header_text_inside_string() -> None:
    # TOML allows U+2028 in a single-line string, so "[foreign]" here is part
    # of the value, not a table header to move out of the span.
    from headroom.mcp_registry.codex import _MARKER_END, _MARKER_START, _evict_foreign_tables

    content = (
        f"{_MARKER_START}\n"
        "[mcp_servers.headroom]\n"
        'note = "x [foreign] #"\n'
        f"{_MARKER_END}\n"
        'model = "gpt-5"\n'
    )
    assert _evict_foreign_tables(content, "headroom", _MARKER_START, _MARKER_END) == content


def test_register_accepts_multiline_inline_table(tmp_path: Path) -> None:
    # Codex accepts an inline table split across lines (#4378); registering must
    # not refuse the file as invalid TOML, and the user's text must be kept as is.
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    original = (
        "[mcp_servers.dingtalk]\n"
        'command = "npx"\n'
        "env = {\n"
        '  DINGTALK_Client_ID = "**********",\n'
        "  \n"
        "    }\n"
    )
    cfg.write_text(original)
    result = _make_registrar(tmp_path).register_server(_spec())
    assert result.status == RegisterStatus.REGISTERED, result.detail
    text = cfg.read_text()
    assert text.startswith(original)
    assert "[mcp_servers.headroom]" in text


def test_register_includes_env_subtable(tmp_path: Path) -> None:
    spec = _spec(env={"HEADROOM_PROXY_URL": "http://127.0.0.1:9000"})
    _make_registrar(tmp_path).register_server(spec)
    text = _config_path(tmp_path).read_text()
    assert "[mcp_servers.headroom.env]" in text
    parsed = tomllib.loads(text)
    assert parsed["mcp_servers"]["headroom"]["env"] == {
        "HEADROOM_PROXY_URL": "http://127.0.0.1:9000"
    }


def test_register_headroom_and_serena_coexist(tmp_path: Path) -> None:
    reg = _make_registrar(tmp_path)

    assert reg.register_server(_spec()).status == RegisterStatus.REGISTERED
    assert reg.register_server(_serena_spec()).status == RegisterStatus.REGISTERED

    text = _config_path(tmp_path).read_text()
    assert "[mcp_servers.headroom]" in text
    assert "[mcp_servers.serena]" in text
    assert "# --- Headroom MCP server ---" in text
    assert "# --- Headroom MCP server: serena ---" in text

    parsed = tomllib.loads(text)
    assert parsed["mcp_servers"]["headroom"]["command"] == _RESOLVED_COMMAND[0]
    assert parsed["mcp_servers"]["serena"]["command"] == "uvx"


def test_register_omits_env_subtable_when_env_empty(tmp_path: Path) -> None:
    _make_registrar(tmp_path).register_server(_spec())
    text = _config_path(tmp_path).read_text()
    assert "[mcp_servers.headroom.env]" not in text


# ----------------------------------------------------------------------
# Idempotency: ALREADY / MISMATCH
# ----------------------------------------------------------------------


def test_register_already_when_block_matches_spec(tmp_path: Path) -> None:
    reg = _make_registrar(tmp_path)
    reg.register_server(_spec())  # first install
    text_before = _config_path(tmp_path).read_text()
    result = reg.register_server(_spec())  # second install, same spec
    assert result.status == RegisterStatus.ALREADY
    # File unchanged.
    assert _config_path(tmp_path).read_text() == text_before


def test_register_mismatch_when_block_differs_no_force(tmp_path: Path) -> None:
    reg = _make_registrar(tmp_path)
    reg.register_server(_spec(env={"HEADROOM_PROXY_URL": "http://127.0.0.1:9999"}))
    text_before = _config_path(tmp_path).read_text()

    result = reg.register_server(_spec())  # no env
    assert result.status == RegisterStatus.MISMATCH
    assert "env" in (result.detail or "")
    assert _config_path(tmp_path).read_text() == text_before  # unchanged


def test_register_force_overwrites_block(tmp_path: Path) -> None:
    reg = _make_registrar(tmp_path)
    reg.register_server(_spec(env={"HEADROOM_PROXY_URL": "http://127.0.0.1:9999"}))
    result = reg.register_server(_spec(), force=True)
    assert result.status == RegisterStatus.REGISTERED
    text = _config_path(tmp_path).read_text()
    assert "9999" not in text


def test_register_force_preserves_user_managed_entry(tmp_path: Path) -> None:
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text(
        '[mcp_servers.headroom]\ncommand = "/usr/local/bin/custom-headroom"\nargs = ["serve"]\n'
    )

    result = _make_registrar(tmp_path).register_server(_spec(), force=True)

    assert result.status == RegisterStatus.MISMATCH
    assert "user-managed" in (result.detail or "").lower()
    assert "/usr/local/bin/custom-headroom" in cfg.read_text()
    assert cfg.read_text().count("[mcp_servers.headroom]") == 1


def test_register_mismatch_when_user_managed_outside_markers(tmp_path: Path) -> None:
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    # User has manually put [mcp_servers.headroom] with different config — no markers.
    cfg.write_text(
        '[mcp_servers.headroom]\ncommand = "/usr/local/bin/custom-headroom"\nargs = ["serve"]\n'
    )
    result = _make_registrar(tmp_path).register_server(_spec())
    assert result.status == RegisterStatus.MISMATCH
    assert "user-managed" in (result.detail or "").lower()
    # Don't overwrite.
    assert "/usr/local/bin/custom-headroom" in cfg.read_text()


# ----------------------------------------------------------------------
# unregister
# ----------------------------------------------------------------------


def test_unregister_removes_marker_block(tmp_path: Path) -> None:
    reg = _make_registrar(tmp_path)
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text("[other_section]\nvalue = 42\n")
    reg.register_server(_spec())
    assert "[mcp_servers.headroom]" in cfg.read_text()

    assert reg.unregister_server("headroom") is True
    text = cfg.read_text()
    assert "[mcp_servers.headroom]" not in text
    assert "# --- Headroom MCP server ---" not in text
    # Surrounding content survives.
    assert "[other_section]" in text


def test_unregister_serena_preserves_headroom_block(tmp_path: Path) -> None:
    reg = _make_registrar(tmp_path)
    reg.register_server(_spec())
    reg.register_server(_serena_spec())

    assert reg.unregister_server("serena") is True
    text = _config_path(tmp_path).read_text()
    assert "[mcp_servers.headroom]" in text
    assert "[mcp_servers.serena]" not in text
    assert "# --- Headroom MCP server ---" in text
    assert "# --- Headroom MCP server: serena ---" not in text


def test_unregister_returns_false_when_no_block(tmp_path: Path) -> None:
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text('model = "gpt-4o"\n')
    assert _make_registrar(tmp_path).unregister_server("headroom") is False


def test_unregister_preserves_user_managed_entry(tmp_path: Path) -> None:
    """User-managed [mcp_servers.headroom] without our markers stays put."""
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text('[mcp_servers.headroom]\ncommand = "/custom/headroom"\n')
    # No markers => unregister is a no-op.
    assert _make_registrar(tmp_path).unregister_server("headroom") is False
    assert "/custom/headroom" in cfg.read_text()


# ----------------------------------------------------------------------
# Round-trip: write → re-read produces equivalent ServerSpec
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        ServerSpec(name="headroom", command=_RESOLVED_COMMAND[0], args=_RESOLVED_ARGS),
        ServerSpec(
            name="headroom",
            command=_RESOLVED_COMMAND[0],
            args=_RESOLVED_ARGS,
            env={"HEADROOM_PROXY_URL": "http://127.0.0.1:9000"},
        ),
        ServerSpec(name="headroom", command="/usr/bin/headroom", args=()),
    ],
)
def test_round_trip(tmp_path: Path, spec: ServerSpec) -> None:
    reg = _make_registrar(tmp_path)
    reg.register_server(spec)
    got = reg.get_server("headroom")
    assert got is not None
    assert got.command == spec.command
    assert got.args == spec.args
    assert got.env == spec.env


# ---------------------------------------------------------------------------
# #733 — encoding / line-ending safety on GBK / CRLF Windows configs
# ---------------------------------------------------------------------------


def test_register_does_not_double_crlf(tmp_path: Path) -> None:
    """A pre-existing CRLF config must not gain ``\\r\\r\\n`` after register."""
    import tomllib

    cfg = _config_path(tmp_path)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_bytes(b'model = "gpt-5"\r\nworkers = 1\r\n')

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.REGISTERED
    raw = cfg.read_bytes()
    assert b"\r\r\n" not in raw
    tomllib.loads(raw.decode("utf-8"))  # still valid TOML


def test_register_preserves_non_ascii_values(tmp_path: Path) -> None:
    """A config with non-ASCII (Chinese) values survives register and stays parseable."""
    import tomllib

    cfg = _config_path(tmp_path)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('model = "gpt-5"\nproject = "比赛/机器人"\n', encoding="utf-8")

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.REGISTERED
    data = tomllib.loads(cfg.read_text(encoding="utf-8"))
    assert data["project"] == "比赛/机器人"
    assert "headroom" in data.get("mcp_servers", {})


# ----------------------------------------------------------------------
# Tables another app appended inside our marker span
# ----------------------------------------------------------------------

# The ChatGPT app's TOML writer appends its tables before the document's
# trailing comment, which is our end marker when our span is last.
_APP_TABLES = (
    "\n[mcp_servers.node_repl]\n"
    'command = "/Applications/ChatGPT.app/Contents/Resources/node_repl"\n'
    "\n[mcp_servers.node_repl.env]\n"
    'NODE_REPL_MODE = "browser"\n'
)


def _app_appends_inside_span(cfg: Path, tables: str = _APP_TABLES.lstrip("\n")) -> None:
    end = "# --- end Headroom MCP server ---"
    cfg.write_text(cfg.read_text().replace(end, tables + end))


# A foreign multi-line string holding a line that reads as our header: the
# line-level move splits the table wrongly, so the rewrite must be refused.
_UNSPLITTABLE = '[notes]\ntext = """\n[mcp_servers.headroom.env]\n"""\n'


def test_unregister_keeps_app_table_inside_span(tmp_path: Path) -> None:
    reg = _make_registrar(tmp_path)
    cfg = _config_path(tmp_path)
    cfg.parent.mkdir()
    cfg.write_text('model = "gpt-5"\n')
    reg.register_server(_spec())
    _app_appends_inside_span(cfg)

    assert reg.unregister_server("headroom") is True

    data = tomllib.loads(cfg.read_text())
    assert "headroom" not in data["mcp_servers"]
    assert data["mcp_servers"]["node_repl"]["env"] == {"NODE_REPL_MODE": "browser"}
    assert data["model"] == "gpt-5"


def test_register_force_keeps_app_table_inside_span(tmp_path: Path) -> None:
    reg = _make_registrar(tmp_path)
    cfg = _config_path(tmp_path)
    reg.register_server(_spec(env={"HEADROOM_PROXY_URL": "http://127.0.0.1:9999"}))
    _app_appends_inside_span(cfg)

    assert reg.register_server(_spec(), force=True).status == RegisterStatus.REGISTERED

    data = tomllib.loads(cfg.read_text())
    assert data["mcp_servers"]["headroom"].get("env") is None
    assert data["mcp_servers"]["node_repl"]["env"] == {"NODE_REPL_MODE": "browser"}
    # The app's table now sits outside our span, so the next unregister keeps it too.
    assert reg.unregister_server("headroom") is True
    assert "node_repl" in tomllib.loads(cfg.read_text())["mcp_servers"]


def test_unregister_keeps_quoted_key_table_inside_span(tmp_path: Path) -> None:
    # The `#` in a quoted key is not a comment.
    reg = _make_registrar(tmp_path)
    cfg = _config_path(tmp_path)
    reg.register_server(_spec())
    _app_appends_inside_span(cfg, '[mcp_servers."foo#bar"]\ncommand = "foreign"\n')
    assert set(tomllib.loads(cfg.read_text())["mcp_servers"]) == {"headroom", "foo#bar"}

    assert reg.unregister_server("headroom") is True

    assert tomllib.loads(cfg.read_text())["mcp_servers"] == {"foo#bar": {"command": "foreign"}}


@pytest.mark.parametrize("inside_span", [_UNSPLITTABLE, "broken =\n"])
def test_refuses_span_rewrite_that_would_change_other_entries(
    tmp_path: Path, inside_span: str
) -> None:
    reg = _make_registrar(tmp_path)
    cfg = _config_path(tmp_path)
    reg.register_server(_spec(env={"HEADROOM_PROXY_URL": "http://127.0.0.1:9999"}))
    _app_appends_inside_span(cfg, inside_span)
    before = cfg.read_text()

    assert reg.unregister_server("headroom") is False
    assert reg.register_server(_spec(), force=True).status == RegisterStatus.FAILED
    assert cfg.read_text() == before


def test_register_escapes_control_chars_in_env_value(tmp_path: Path) -> None:
    """A newline in an env value must be escaped so the block stays valid TOML.

    TOML basic strings forbid literal control characters other than tab, so a
    multi-line value (e.g. a PEM key in an env var) rendered with only ``\\``
    and ``"`` escaping produced unparseable TOML. The write guard then rejected
    the whole registration with a misleading "file does not parse" error.
    """
    reg = _make_registrar(tmp_path)
    pem = "-----BEGIN KEY-----\nabc\n-----END KEY-----"

    result = reg.register_server(_spec(env={"PEM": pem}), force=True)

    assert result.status == RegisterStatus.REGISTERED
    # The rendered config parses and round-trips the value verbatim.
    parsed = tomllib.loads(_config_path(tmp_path).read_text())
    assert parsed["mcp_servers"]["headroom"]["env"]["PEM"] == pem
    assert reg.get_server("headroom").env["PEM"] == pem


# ----------------------------------------------------------------------
# Automatic retrieval refresh keeps the user's enablement and options.
# ----------------------------------------------------------------------


def _toml_registrar(kind: str, tmp_path: Path):
    from headroom.mcp_registry.grok import GrokRegistrar

    return (CodexRegistrar if kind == "codex" else GrokRegistrar)(home_dir=tmp_path)


def _retrieval(port: int) -> ServerSpec:
    return ServerSpec(
        name="headroom",
        command="/usr/bin/python",
        args=_RESOLVED_ARGS,
        env={"HEADROOM_PROXY_URL": f"http://127.0.0.1:{port}"},
    )


def _refresh(registrar, port: int):
    """What the wrap path does: prepare_refresh, then a forced register."""
    return registrar.register_server(registrar.prepare_refresh(_retrieval(port)), force=True)


def _edit_headroom_table(registrar, line: str) -> None:
    config = registrar._config_file
    text = config.read_text(encoding="utf-8")
    config.write_text(
        text.replace("[mcp_servers.headroom]\n", f"[mcp_servers.headroom]\n{line}\n", 1),
        encoding="utf-8",
        newline="\n",
    )


@pytest.mark.parametrize("kind", ["codex", "grok"])
@pytest.mark.parametrize("edit", ["startup_timeout_sec = 30", "enabled = false"])
@pytest.mark.parametrize("new_port", [8787, 9999], ids=["same-port", "changed-port"])
def test_retrieval_refresh_keeps_user_options(tmp_path, kind, edit, new_port):
    registrar = _toml_registrar(kind, tmp_path)
    assert registrar.register_server(_retrieval(8787)).ok
    _edit_headroom_table(registrar, edit)

    result = _refresh(registrar, new_port)

    assert result.ok
    kept = registrar.get_server("headroom")
    if edit == "enabled = false":
        assert kept.enabled is False
        assert "startup_timeout_sec" not in kept.extra
    else:
        assert kept.enabled is True
        assert kept.extra == {"startup_timeout_sec": 30}
    assert kept.env == {"HEADROOM_PROXY_URL": f"http://127.0.0.1:{new_port}"}
    if new_port == 8787:
        assert result.status == RegisterStatus.ALREADY
    # Still valid TOML with exactly one headroom table.
    data = tomllib.loads(registrar._config_file.read_text(encoding="utf-8"))
    assert list(data["mcp_servers"]) == ["headroom"]


def test_retrieval_refresh_keeps_nested_option_tables(tmp_path):
    registrar = _toml_registrar("codex", tmp_path)
    assert registrar.register_server(_retrieval(8787)).ok
    from headroom.mcp_registry.codex import _marker_end

    config = registrar._config_file
    text = config.read_text(encoding="utf-8")
    end = _marker_end("headroom")
    assert end in text
    config.write_text(
        text.replace(end, '[mcp_servers.headroom.tools.x]\napproval_mode = "approve"\n' + end, 1),
        encoding="utf-8",
        newline="\n",
    )
    assert _refresh(registrar, 9999).ok
    kept = registrar.get_server("headroom")
    assert kept.extra["tools"] == {"x": {"approval_mode": "approve"}}


def test_explicit_forced_install_still_replaces_user_options(tmp_path):
    registrar = _toml_registrar("codex", tmp_path)
    assert registrar.register_server(_retrieval(8787)).ok
    _edit_headroom_table(registrar, "enabled = false")
    # `headroom mcp install --force` does not call prepare_refresh.
    assert registrar.register_server(_retrieval(8787), force=True).ok
    assert registrar.get_server("headroom").enabled is True


def test_refresh_fails_closed_when_an_option_cannot_be_rewritten(tmp_path):
    import datetime

    registrar = _toml_registrar("codex", tmp_path)
    assert registrar.register_server(_retrieval(8787)).ok
    _edit_headroom_table(registrar, "since = 2026-01-01")
    before = registrar._config_file.read_text(encoding="utf-8")
    assert isinstance(registrar.get_server("headroom").extra["since"], datetime.date)

    result = _refresh(registrar, 9999)

    assert result.status == RegisterStatus.FAILED
    assert registrar._config_file.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("kind", ["codex", "grok"])
@pytest.mark.parametrize("new_port", [8787, 9999], ids=["same-port", "changed-port"])
def test_refresh_leaves_option_tables_outside_the_block_alone(tmp_path, kind, new_port):
    registrar = _toml_registrar(kind, tmp_path)
    assert registrar.register_server(_retrieval(8787)).ok
    config = registrar._config_file
    outside = '\n[mcp_servers.headroom.tools.x]\napproval_mode = "approve"\n'
    config.write_text(config.read_text(encoding="utf-8") + outside, encoding="utf-8", newline="\n")

    result = _refresh(registrar, new_port)

    assert result.ok
    text = config.read_text(encoding="utf-8")
    assert text.count("[mcp_servers.headroom.tools.x]") == 1
    data = tomllib.loads(text)  # a duplicate table would not parse
    assert data["mcp_servers"]["headroom"]["tools"] == {"x": {"approval_mode": "approve"}}
    kept = registrar.get_server("headroom")
    assert kept.command == "/usr/bin/python"
    assert kept.env == {"HEADROOM_PROXY_URL": f"http://127.0.0.1:{new_port}"}
    # A later wrap still recognizes the Headroom block.
    assert _refresh(registrar, new_port).ok


def test_failed_rewrite_never_deletes_the_launch_command(tmp_path):
    registrar = _toml_registrar("codex", tmp_path)
    assert registrar.register_server(_retrieval(8787)).ok
    _edit_headroom_table(registrar, "since = 2026-01-01")
    before = registrar._config_file.read_text(encoding="utf-8")
    assert _refresh(registrar, 9999).status == RegisterStatus.FAILED
    assert registrar._config_file.read_text(encoding="utf-8") == before
    assert registrar.get_server("headroom").command == "/usr/bin/python"


@pytest.mark.parametrize("kind", ["codex", "grok"])
@pytest.mark.parametrize("new_port", [8787, 9999], ids=["same-port", "changed-port"])
def test_refresh_keeps_sibling_tables_split_across_the_markers(tmp_path, kind, new_port):
    from headroom.mcp_registry.codex import _marker_end

    registrar = _toml_registrar(kind, tmp_path)
    assert registrar.register_server(_retrieval(8787)).ok
    config = registrar._config_file
    end = _marker_end("headroom")
    x = '[mcp_servers.headroom.tools.x]\napproval_mode = "approve"\n'
    y = '\n[mcp_servers.headroom.tools.y]\napproval_mode = "approve"\n'
    text = config.read_text(encoding="utf-8")
    assert end in text
    config.write_text(text.replace(end, x + end, 1) + y, encoding="utf-8", newline="\n")

    result = _refresh(registrar, new_port)

    assert result.ok
    final = config.read_text(encoding="utf-8")
    assert final.count("[mcp_servers.headroom.tools.x]") == 1
    assert final.count("[mcp_servers.headroom.tools.y]") == 1
    assert tomllib.loads(final)["mcp_servers"]["headroom"]["tools"] == {
        "x": {"approval_mode": "approve"},
        "y": {"approval_mode": "approve"},
    }
    kept = registrar.get_server("headroom")
    assert kept.env == {"HEADROOM_PROXY_URL": f"http://127.0.0.1:{new_port}"}
    assert _refresh(registrar, new_port).ok


@pytest.mark.parametrize("kind", ["codex", "grok"])
def test_refresh_with_parent_table_declared_after_the_markers(tmp_path, kind):
    from headroom.mcp_registry.codex import _marker_end

    registrar = _toml_registrar(kind, tmp_path)
    assert registrar.register_server(_retrieval(8787)).ok
    config = registrar._config_file
    end = _marker_end("headroom")
    x = '[mcp_servers.headroom.tools.x]\napproval_mode = "approve"\n'
    parent = '\n[mcp_servers.headroom.tools]\ny = { approval_mode = "approve" }\n'
    text = config.read_text(encoding="utf-8")
    config.write_text(text.replace(end, x + end, 1) + parent, encoding="utf-8", newline="\n")
    assert registrar.get_server("headroom").extra["tools"]["x"]  # original parses

    result = _refresh(registrar, 9999)

    assert result.ok and result.status == RegisterStatus.REGISTERED
    final = config.read_text(encoding="utf-8")
    assert final.count("[mcp_servers.headroom.tools]") == 1
    data = tomllib.loads(final)["mcp_servers"]["headroom"]
    assert data["tools"] == {
        "x": {"approval_mode": "approve"},
        "y": {"approval_mode": "approve"},
    }
    assert data["env"] == {"HEADROOM_PROXY_URL": "http://127.0.0.1:9999"}
    assert _refresh(registrar, 9999).ok


def test_empty_option_tables_keep_their_header(tmp_path):
    from headroom.mcp_registry.codex import _render_block

    block = _render_block(
        ServerSpec("headroom", "/bin/x", extra={"tools": {"x": {}}, "other": {"a": {"b": 1}}})
    )
    assert tomllib.loads(block)["mcp_servers"]["headroom"]["tools"] == {"x": {}}
    assert "[mcp_servers.headroom.other]" not in block
    assert "[mcp_servers.headroom.other.a]" in block


@pytest.mark.parametrize("kind", ["codex", "grok"])
def test_refresh_keeps_empty_child_table_under_parent_declared_after_markers(tmp_path, kind):
    from headroom.mcp_registry.codex import _marker_end

    registrar = _toml_registrar(kind, tmp_path)
    assert registrar.register_server(_retrieval(8787)).ok
    config = registrar._config_file
    end = _marker_end("headroom")
    parent = '\n[mcp_servers.headroom.tools]\ny = { approval_mode = "approve" }\n'
    text = config.read_text(encoding="utf-8")
    config.write_text(
        text.replace(end, "[mcp_servers.headroom.tools.x]\n" + end, 1) + parent,
        encoding="utf-8",
        newline="\n",
    )
    assert registrar.get_server("headroom").extra["tools"]["x"] == {}  # original parses

    result = _refresh(registrar, 9999)

    assert result.ok and result.status == RegisterStatus.REGISTERED
    final = config.read_text(encoding="utf-8")
    assert final.count("[mcp_servers.headroom.tools]") == 1
    assert final.count("[mcp_servers.headroom.tools.x]") == 1
    data = tomllib.loads(final)["mcp_servers"]["headroom"]
    assert data["tools"] == {"x": {}, "y": {"approval_mode": "approve"}}
    assert data["env"] == {"HEADROOM_PROXY_URL": "http://127.0.0.1:9999"}
    assert _refresh(registrar, 9999).ok


def test_empty_dict_options_render_as_their_own_tables():
    from headroom.mcp_registry.codex import _render_block

    block = _render_block(ServerSpec("headroom", "/bin/x", extra={"tools": {"x": {}}, "e": {}}))
    assert "[mcp_servers.headroom.tools.x]" in block
    assert "[mcp_servers.headroom.tools]" not in block
    assert "[mcp_servers.headroom.e]" in block
    assert tomllib.loads(block)["mcp_servers"]["headroom"]["tools"] == {"x": {}}


@pytest.mark.parametrize("kind", ["codex", "grok"])
@pytest.mark.parametrize("new_port", [8787, 9999], ids=["same-port", "changed-port"])
def test_refresh_keeps_the_scope_of_assignments_after_the_end_marker(tmp_path, kind, new_port):
    from headroom.mcp_registry.codex import _marker_end

    registrar = _toml_registrar(kind, tmp_path)
    assert registrar.register_server(_retrieval(8787)).ok
    config = registrar._config_file
    end = _marker_end("headroom")
    text = config.read_text(encoding="utf-8")
    text = text.replace("[mcp_servers.headroom]\n", "[mcp_servers.headroom]\ntools = {}\n", 1)
    config.write_text(
        text.replace(end, end + '\nCUSTOM_LABEL = "keep"', 1), encoding="utf-8", newline="\n"
    )
    before = tomllib.loads(config.read_text(encoding="utf-8"))["mcp_servers"]["headroom"]
    assert before["env"]["CUSTOM_LABEL"] == "keep" and before["tools"] == {}

    result = _refresh(registrar, new_port)

    assert result.ok
    data = tomllib.loads(config.read_text(encoding="utf-8"))["mcp_servers"]["headroom"]
    assert data["env"] == {
        "HEADROOM_PROXY_URL": f"http://127.0.0.1:{new_port}",
        "CUSTOM_LABEL": "keep",
    }
    assert data["tools"] == {}
    assert _refresh(registrar, new_port).ok


@pytest.mark.parametrize("kind", ["codex", "grok"])
def test_return_to_default_port_keeps_assignments_after_the_end_marker(tmp_path, monkeypatch, kind):
    from headroom.mcp_registry.codex import _marker_end

    registrar = _toml_registrar(kind, tmp_path)
    _install_spec(monkeypatch)
    custom = build_headroom_spec("http://127.0.0.1:9999")
    assert registrar.register_server(custom).ok
    config = registrar._config_file
    end = _marker_end("headroom")
    text = config.read_text(encoding="utf-8")
    config.write_text(
        text.replace(end, end + '\nCUSTOM_LABEL = "keep"', 1), encoding="utf-8", newline="\n"
    )

    default = build_headroom_spec()
    assert default.env == {}
    result = registrar.register_server(registrar.prepare_refresh(default), force=True)

    assert result.ok
    env = tomllib.loads(config.read_text(encoding="utf-8"))["mcp_servers"]["headroom"]["env"]
    assert env == {"CUSTOM_LABEL": "keep"}


def test_refresh_refuses_when_trailing_assignments_cannot_keep_their_table(tmp_path):
    from dataclasses import replace

    from headroom.mcp_registry.codex import _marker_end

    registrar = _toml_registrar("codex", tmp_path)
    bare = ServerSpec(name="headroom", command="/usr/bin/python", args=_RESOLVED_ARGS)
    assert registrar.register_server(bare).ok
    config = registrar._config_file
    end = _marker_end("headroom")
    text = config.read_text(encoding="utf-8")
    config.write_text(
        text.replace(end, end + '\nLABEL = "keep"', 1), encoding="utf-8", newline="\n"
    )
    before = config.read_text(encoding="utf-8")
    assert tomllib.loads(before)["mcp_servers"]["headroom"]["LABEL"] == "keep"

    # The label belongs to the top table; adding an option table would move it.
    result = registrar.register_server(replace(bare, extra={"tools": {}}), force=True)

    assert result.status == RegisterStatus.FAILED
    assert config.read_text(encoding="utf-8") == before


@pytest.mark.windows_newline
def test_enola_refresh_over_crlf_config_writes_lf_and_keeps_user_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom import fsutil

    fdopen = fsutil.os.fdopen
    writes: list[dict] = []

    def checked_fdopen(*args, **kwargs):  # type: ignore[no-untyped-def]
        writes.append(kwargs)
        assert kwargs.get("encoding") == "utf-8"
        assert kwargs.get("newline") == ""
        return fdopen(*args, **kwargs)

    monkeypatch.setattr(fsutil.os, "fdopen", checked_fdopen)
    registrar = _make_registrar(tmp_path)
    config = tmp_path / ".codex" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_bytes(b'model = "o3"\r\n\r\n[mcp_servers.other]\r\ncommand = "other"\r\n')
    spec = ServerSpec(name="enola", command="/bin/enola", args=("mcp",), env={"A": "1"})

    assert registrar.register_server(spec).status is RegisterStatus.REGISTERED
    assert registrar.register_server(spec).status is RegisterStatus.ALREADY
    raw = config.read_bytes()
    assert b"\r" not in raw
    data = tomllib.loads(raw.decode())
    assert data["model"] == "o3"
    assert data["mcp_servers"]["other"]["command"] == "other"
    assert data["mcp_servers"]["enola"]["command"] == "/bin/enola"
    assert writes


@pytest.mark.parametrize("kind", ["codex", "grok"])
def test_refresh_does_not_redeclare_enabled_set_after_the_end_marker(tmp_path, kind):
    from headroom.mcp_registry.codex import _marker_end

    registrar = _toml_registrar(kind, tmp_path)
    old = ServerSpec(name="headroom", command="/old/python", args=_RESOLVED_ARGS)
    assert registrar.register_server(old).ok
    config = registrar._config_file
    end = _marker_end("headroom")
    text = config.read_text(encoding="utf-8")
    config.write_text(
        text.replace(end, end + "\nenabled = false", 1), encoding="utf-8", newline="\n"
    )
    assert registrar.get_server("headroom").enabled is False

    new = ServerSpec(name="headroom", command="/new/python", args=_RESOLVED_ARGS)
    result = registrar.register_server(registrar.prepare_refresh(new), force=True)

    assert result.ok, result.detail
    data = tomllib.loads(config.read_text(encoding="utf-8"))["mcp_servers"]["headroom"]
    assert data["command"] == "/new/python"
    assert data["enabled"] is False
    assert config.read_text(encoding="utf-8").count("enabled") == 1


@pytest.mark.parametrize("kind", ["codex", "grok"])
def test_refresh_ignores_unicode_line_separators_when_scoping_trailing_assignments(tmp_path, kind):
    from headroom.mcp_registry.codex import _marker_end

    registrar = _toml_registrar(kind, tmp_path)
    assert registrar.register_server(_retrieval(9999)).ok
    config = registrar._config_file
    end = _marker_end("headroom")
    text = config.read_text(encoding="utf-8")
    text = text.replace("[mcp_servers.headroom]\n", "[mcp_servers.headroom]\ntools = {}\n", 1)
    # U+2028 is not a TOML line break, so "[fake]" is still part of the comment.
    config.write_text(
        text.replace(end, end + '\n# note\u2028[fake]\nCUSTOM_LABEL = "keep"', 1),
        encoding="utf-8",
        newline="\n",
    )
    before = tomllib.loads(config.read_text(encoding="utf-8"))["mcp_servers"]["headroom"]
    assert before["env"]["CUSTOM_LABEL"] == "keep"

    result = _refresh(registrar, 9998)

    assert result.ok, result.detail
    data = tomllib.loads(config.read_text(encoding="utf-8"))["mcp_servers"]["headroom"]
    assert data["env"] == {
        "HEADROOM_PROXY_URL": "http://127.0.0.1:9998",
        "CUSTOM_LABEL": "keep",
    }
    assert data["tools"] == {}


@pytest.mark.parametrize("kind", ["codex", "grok"])
def test_refresh_ignores_header_lookalikes_inside_multiline_strings(tmp_path, kind):
    from headroom.mcp_registry.codex import _marker_end

    registrar = _toml_registrar(kind, tmp_path)
    assert registrar.register_server(_retrieval(9999)).ok
    config = registrar._config_file
    end = _marker_end("headroom")
    text = config.read_text(encoding="utf-8")
    text = text.replace("[mcp_servers.headroom]\n", "[mcp_servers.headroom]\ntools = {}\n", 1)
    lookalike = (
        '\n[mcp_servers.headroom.custom]\nNOTE = """example\n[mcp_servers.headroom.tools]\n"""\n'
    )
    config.write_text(
        text.replace(end, lookalike + end + '\nCUSTOM_LABEL = "keep"', 1),
        encoding="utf-8",
        newline="\n",
    )
    before = tomllib.loads(config.read_text(encoding="utf-8"))["mcp_servers"]["headroom"]
    assert before["custom"]["CUSTOM_LABEL"] == "keep"

    result = _refresh(registrar, 9998)

    assert result.ok, result.detail
    data = tomllib.loads(config.read_text(encoding="utf-8"))["mcp_servers"]["headroom"]
    assert data["custom"]["CUSTOM_LABEL"] == "keep"
    assert data["tools"] == {}
    assert data["env"] == {"HEADROOM_PROXY_URL": "http://127.0.0.1:9998"}


@pytest.mark.parametrize("kind", ["codex", "grok"])
def test_refresh_scopes_trailing_assignments_past_multiline_inline_tables(tmp_path, kind):
    from headroom.mcp_registry.codex import _marker_end

    registrar = _toml_registrar(kind, tmp_path)
    assert registrar.register_server(_retrieval(9999)).ok
    config = registrar._config_file
    end = _marker_end("headroom")
    text = config.read_text(encoding="utf-8")
    # TOML 1.1: an inline table may span lines and end with a trailing comma.
    text = text.replace(
        "[mcp_servers.headroom]\n",
        "[mcp_servers.headroom]\ntools = {\n  a = 1,\n}\n",
        1,
    )
    config.write_text(
        text.replace(end, end + '\nCUSTOM_LABEL = "keep"', 1), encoding="utf-8", newline="\n"
    )
    before = registrar.get_server("headroom")
    assert before is not None and before.env["CUSTOM_LABEL"] == "keep"

    result = _refresh(registrar, 9998)

    assert result.ok, result.detail
    after = registrar.get_server("headroom")
    assert after is not None
    assert after.env == {
        "HEADROOM_PROXY_URL": "http://127.0.0.1:9998",
        "CUSTOM_LABEL": "keep",
    }
    assert after.extra["tools"] == {"a": 1}
