from __future__ import annotations

import json
import re
from pathlib import Path

import click
import pytest

from headroom.providers.copilot.vscode import (
    configure_vscode_proxy_settings,
    copilot_harness_settings_enabled,
    remove_vscode_proxy_settings,
    unrouted_vscode_profiles,
    vscode_proxy_url,
    vscode_settings_path,
)


@pytest.mark.parametrize(
    ("platform", "env", "expected"),
    [
        (
            "darwin",
            {"HOME": "/Users/a"},
            "/Users/a/Library/Application Support/Code/User/settings.json",
        ),
        (
            "win32",
            {"APPDATA": "C:/Users/A/AppData/Roaming"},
            "C:/Users/A/AppData/Roaming/Code/User/settings.json",
        ),
        ("linux", {"HOME": "/home/a"}, "/home/a/.config/Code/User/settings.json"),
        ("linux", {"HOME": "/home/a", "XDG_CONFIG_HOME": "/cfg"}, "/cfg/Code/User/settings.json"),
    ],
)
def test_vscode_settings_path_is_cross_platform(
    platform: str, env: dict[str, str], expected: str
) -> None:
    assert str(vscode_settings_path(platform=platform, environ=env)).replace("\\", "/") == expected


def test_proxy_url_carries_project_without_changing_model() -> None:
    assert vscode_proxy_url(8787, "my project") == "http://127.0.0.1:8787/p/my%20project"


def test_configure_update_and_remove_preserve_jsonc_verbatim(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    original = '{\n\t// user comment\n\t"editor.fontSize": 15,\n}\n'
    path.write_text(original, encoding="utf-8")

    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:8787") == "added"
    configured = path.read_text(encoding="utf-8")
    assert "editor.fontSize" in configured
    assert "user comment" in configured
    assert '"github.copilot.advanced.debug.overrideProxyUrl"' in configured
    assert '"github.copilot.advanced.debug.overrideCapiUrl"' in configured
    # `overrideAuthType` is deliberately absent: no such setting exists in the
    # modern Copilot Chat extension, and writing one made VS Code flag an
    # unknown key while doing nothing (#3076).
    assert "overrideAuthType" not in configured

    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:9999") == "updated"
    assert "9999" in path.read_text(encoding="utf-8")
    assert "8787" not in path.read_text(encoding="utf-8")

    assert remove_vscode_proxy_settings(path) is True
    assert path.read_text(encoding="utf-8") == original
    assert remove_vscode_proxy_settings(path) is False


def _live_settings(path: Path) -> dict[str, object]:
    """Parse the written JSONC the way VS Code does: comments and trailing commas ignored."""
    lines = path.read_text(encoding="utf-8").splitlines()
    body = "\n".join(line for line in lines if not line.strip().startswith("//"))
    return json.loads(body.replace(",\n}", "\n}"))


def test_configure_keeps_new_chats_on_the_local_harness(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    original = '{\n\t"editor.fontSize": 15\n}\n'
    path.write_text(original, encoding="utf-8")

    configure_vscode_proxy_settings(path, "http://127.0.0.1:8787")

    # A chat on the Copilot harness ignores the endpoint overrides. VS Code 1.147
    # defaults both harness preferences to true and can switch the Local agent off
    # by experiment, so all three are pinned explicitly.
    settings = _live_settings(path)
    assert settings["chat.defaultToCopilotHarness"] is False
    assert settings["chat.editor.preferCopilotHarness"] is False
    assert settings["chat.editor.localAgent.enabled"] is True
    assert copilot_harness_settings_enabled(path) == []
    assert remove_vscode_proxy_settings(path) is True
    assert path.read_text(encoding="utf-8") == original


def test_configure_upgrades_a_block_written_before_the_harness_settings(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    original = '{\n\t"editor.fontSize": 15\n}\n'
    path.write_text(
        '{\n\t"editor.fontSize": 15,\n'
        "\t// --- Headroom Copilot proxy --- (comma-added)\n"
        '\t"github.copilot.advanced.debug.overrideProxyUrl": "http://127.0.0.1:8787",\n'
        '\t"github.copilot.advanced.debug.overrideAuthType": "token",\n'
        '\t"github.copilot.advanced.debug.overrideCapiUrl": "http://127.0.0.1:8787"\n'
        "\t// --- end Headroom Copilot proxy ---\n}\n",
        encoding="utf-8",
    )

    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:8787") == "updated"

    settings = _live_settings(path)
    assert settings["chat.defaultToCopilotHarness"] is False
    assert settings["chat.editor.preferCopilotHarness"] is False
    assert settings["chat.editor.localAgent.enabled"] is True
    assert "github.copilot.advanced.debug.overrideAuthType" not in settings
    assert remove_vscode_proxy_settings(path) is True
    assert path.read_text(encoding="utf-8") == original


def test_configure_reports_a_user_disabled_local_agent(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text('{\n\t"chat.editor.localAgent.enabled": false\n}\n', encoding="utf-8")

    configure_vscode_proxy_settings(path, "http://127.0.0.1:8787")

    # Without the Local agent every chat runs on the Copilot harness.
    assert _live_settings(path)["chat.editor.localAgent.enabled"] is False
    assert copilot_harness_settings_enabled(path) == ["chat.editor.localAgent.enabled"]


@pytest.mark.parametrize("user_value", [True, False])
def test_configure_leaves_a_harness_setting_the_user_already_chose(
    tmp_path: Path, user_value: bool
) -> None:
    path = tmp_path / "settings.json"
    original = f'{{\n\t"chat.defaultToCopilotHarness": {json.dumps(user_value)},\n}}\n'
    path.write_text(original, encoding="utf-8")

    for _ in range(2):  # a re-run must not start writing the key either
        configure_vscode_proxy_settings(path, "http://127.0.0.1:8787")
        configured = path.read_text(encoding="utf-8")
        # A second copy inside the block would win silently: JSONC keeps the last one.
        assert configured.count('"chat.defaultToCopilotHarness"') == 1
        settings = _live_settings(path)
        assert settings["chat.defaultToCopilotHarness"] is user_value
        assert settings["chat.editor.preferCopilotHarness"] is False
        assert copilot_harness_settings_enabled(path) == (
            ["chat.defaultToCopilotHarness"] if user_value else []
        )

    assert remove_vscode_proxy_settings(path) is True
    assert path.read_text(encoding="utf-8") == original


def test_configure_refuses_malformed_and_unmanaged_override(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    for original in (
        "{broken",
        '{"github.copilot.advanced.debug.overrideProxyUrl":"http://other"}',
        '{"github.copilot.advanced.debug.overrideCapiUrl":"http://other"}',
    ):
        path.write_text(original, encoding="utf-8")
        with pytest.raises(click.ClickException, match="did not overwrite|refusing"):
            configure_vscode_proxy_settings(path, "http://127.0.0.1:8787")
        assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    "original",
    [
        '{\n  "settingsSync.ignoredSettings": [\n'
        '    "github.copilot.advanced.debug.overrideProxyUrl",\n'
        '    "github.copilot.advanced.debug.overrideCapiUrl"\n  ]\n}\n',
        '{\n  // "github.copilot.advanced.debug.overrideProxyUrl": "http://old",\n'
        '  /* "github.copilot.advanced.debug.overrideAuthType": "token" */\n'
        '  "editor.tabSize": 2\n}\n',
        '{\n  "editor.tabSize": 2\n'
        '  // "github.copilot.advanced.debug.overrideProxyUrl": "http://old"\n}\n',
        '{\n  "http.proxy": "http://host" /* a */\n  // old, "quoted"\n}\n',
    ],
    ids=["settings-sync-ignore-list", "commented-out", "commented-out-last", "trailing-comments"],
)
def test_configure_ignores_override_key_names_that_are_not_settings(
    tmp_path: Path, original: str
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(original, encoding="utf-8")

    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:8788") == "added"
    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:8789") == "updated"
    assert remove_vscode_proxy_settings(path)
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("prefix", [b"", b"\xef\xbb\xbf"])
def test_configure_and_remove_preserve_windows_line_endings_and_bom(
    tmp_path: Path, prefix: bytes
) -> None:
    path = tmp_path / "settings.json"
    original = prefix + b'{\r\n\t"editor.fontSize": 15\r\n}\r\n'
    path.write_bytes(original)

    configure_vscode_proxy_settings(path, "http://127.0.0.1:8787")
    assert path.read_bytes().startswith(prefix + b"{\r\n")
    assert remove_vscode_proxy_settings(path) is True
    assert path.read_bytes() == original


def test_configure_refuses_duplicate_managed_markers(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    original = (
        "{\n"
        "// --- Headroom Copilot proxy ---\n"
        "// --- end Headroom Copilot proxy ---\n"
        "// --- Headroom Copilot proxy ---\n"
        "// --- end Headroom Copilot proxy ---\n"
        "}\n"
    )
    path.write_text(original, encoding="utf-8")

    with pytest.raises(click.ClickException, match="marker block"):
        configure_vscode_proxy_settings(path, "http://127.0.0.1:8787")
    assert path.read_text(encoding="utf-8") == original


def _write_profiles(tmp_path: Path, state: object) -> Path:
    user_dir = tmp_path / "User"
    storage = user_dir / "globalStorage" / "storage.json"
    storage.parent.mkdir(parents=True)
    storage.write_text(state if isinstance(state, str) else json.dumps(state), encoding="utf-8")
    return user_dir


def test_unrouted_profiles_lists_only_profiles_with_their_own_settings(tmp_path: Path) -> None:
    user_dir = _write_profiles(
        tmp_path,
        {
            "userDataProfiles": [
                {"location": "6c87cdb4", "name": "Work"},
                {"location": "-1f2e3d", "name": "Negative hash"},
                {"location": "aa11", "name": "Shared", "useDefaultFlags": {"settings": True}},
                {"location": "../escape", "name": "Traversal"},
                {"location": {"scheme": "vscode-remote", "path": "/p"}, "name": "Remote"},
                "not-a-profile",
            ]
        },
    )

    assert unrouted_vscode_profiles(user_dir) == [
        ("Work", user_dir / "profiles" / "6c87cdb4" / "settings.json"),
        ("Negative hash", user_dir / "profiles" / "-1f2e3d" / "settings.json"),
    ]


@pytest.mark.parametrize("managed", [True, False])
def test_unrouted_profiles_skips_a_profile_that_overrides_both_endpoints(
    tmp_path: Path, managed: bool
) -> None:
    user_dir = _write_profiles(
        tmp_path, {"userDataProfiles": [{"location": "6c87cdb4", "name": "Work"}]}
    )
    profile_settings = user_dir / "profiles" / "6c87cdb4" / "settings.json"
    profile_settings.parent.mkdir(parents=True)
    if managed:
        configure_vscode_proxy_settings(profile_settings, "http://127.0.0.1:8787")
    else:
        profile_settings.write_text(
            """{
    "github.copilot.advanced.debug.overrideProxyUrl": "http://127.0.0.1:8787",
    "github.copilot.advanced.debug.overrideCapiUrl": "http://127.0.0.1:8787",
}
""",
            encoding="utf-8",
        )

    assert unrouted_vscode_profiles(user_dir) == []


@pytest.mark.parametrize(
    "settings",
    [
        # The marker is itself a comment, so on its own it proves nothing.
        """{
    // --- Headroom Copilot proxy ---
}
""",
        """{
    // --- Headroom Copilot proxy ---
    // "github.copilot.advanced.debug.overrideProxyUrl": "http://127.0.0.1:8787",
    // "github.copilot.advanced.debug.overrideCapiUrl": "http://127.0.0.1:8787"
    // --- end Headroom Copilot proxy ---
}
""",
        """{
    "note": "// --- Headroom Copilot proxy ---",
    "github.copilot.advanced.debug.overrideCapiUrl": "http://127.0.0.1:8787"
}
""",
        '{ "github.copilot.advanced.debug.overrideCapiUrl": ',
    ],
    ids=["marker-only", "commented-out-keys", "one-key", "unparseable"],
)
def test_unrouted_profiles_counts_only_live_override_settings(
    tmp_path: Path, settings: str
) -> None:
    user_dir = _write_profiles(
        tmp_path, {"userDataProfiles": [{"location": "6c87cdb4", "name": "Work"}]}
    )
    profile_settings = user_dir / "profiles" / "6c87cdb4" / "settings.json"
    profile_settings.parent.mkdir(parents=True)
    profile_settings.write_text(settings, encoding="utf-8")

    assert unrouted_vscode_profiles(user_dir) == [("Work", profile_settings)]


@pytest.mark.parametrize("state", ["{not json", [], {"userDataProfiles": {"a": 1}}, {}])
def test_unrouted_profiles_tolerates_unexpected_vscode_state(tmp_path: Path, state: object) -> None:
    assert unrouted_vscode_profiles(_write_profiles(tmp_path, state)) == []


@pytest.mark.parametrize(
    "original",
    [
        '{\n    "editor.tabSize": 2\n}\n/* Example:\n{ "a": 1 }\n*/\n',
        '{\n    "editor.tabSize": 2\n}\n// closing brace: }\n',
        '{\n    "editor.tabSize": 2\n    /* Example: { "a": 1 } */\n}\n/* } */\n',
    ],
    ids=["block-comment-after-root", "line-comment-after-root", "block-comments-both-sides"],
)
def test_configure_writes_inside_the_root_object_not_a_trailing_comment(
    tmp_path: Path, original: str
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(original, encoding="utf-8")

    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:8787") == "added"

    # Drop block comments first; _live_settings only handles line comments.
    active = tmp_path / "active.json"
    written = path.read_text(encoding="utf-8")
    active.write_text(re.sub(r"/\*.*?\*/", "", written, flags=re.DOTALL), encoding="utf-8")
    settings = _live_settings(active)
    assert settings["github.copilot.advanced.debug.overrideProxyUrl"] == "http://127.0.0.1:8787"
    assert settings["github.copilot.advanced.debug.overrideCapiUrl"] == "http://127.0.0.1:8787"
    assert remove_vscode_proxy_settings(path) is True
    assert path.read_text(encoding="utf-8") == original


def test_remove_keeps_trailing_spaces_on_a_comment_and_the_blank_line(tmp_path: Path) -> None:
    """A line comment's trailing spaces and the blank line before } survive removal."""
    path = tmp_path / "settings.json"
    original = '{\n"editor.tabSize": 2\n// keep this comment  \n\n}\n'
    path.write_text(original, encoding="utf-8")

    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:8787") == "added"
    settings = _live_settings(path)
    assert settings["github.copilot.advanced.debug.overrideProxyUrl"] == "http://127.0.0.1:8787"
    assert settings["github.copilot.advanced.debug.overrideCapiUrl"] == "http://127.0.0.1:8787"
    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:8789") == "updated"
    assert remove_vscode_proxy_settings(path) is True
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    "original",
    [
        b'{\n  "editor.tabSize": 2\r}\n',
        b'{\r  "editor.tabSize": 2\r}\r',
    ],
    ids=["bare-cr-before-brace", "cr-only"],
)
def test_configure_and_remove_keep_a_bare_carriage_return(tmp_path: Path, original: bytes) -> None:
    """A bare CR is a line break, so cleanup must not swallow the setting before it."""
    path = tmp_path / "settings.json"
    path.write_bytes(original)

    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:8787") == "added"
    settings = _live_settings(path)
    assert settings["editor.tabSize"] == 2
    assert settings["github.copilot.advanced.debug.overrideProxyUrl"] == "http://127.0.0.1:8787"
    assert settings["github.copilot.advanced.debug.overrideCapiUrl"] == "http://127.0.0.1:8787"

    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:8789") == "updated"
    settings = _live_settings(path)
    assert settings["editor.tabSize"] == 2
    assert settings["github.copilot.advanced.debug.overrideProxyUrl"] == "http://127.0.0.1:8789"

    assert remove_vscode_proxy_settings(path) is True
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "original",
    [
        b'{\n  // existing override\r  "github.copilot.advanced.debug.overrideProxyUrl": "http://127.0.0.1:9999"\n}\n',
        b'{\r  // existing override\r  "github.copilot.advanced.debug.overrideProxyUrl": "http://127.0.0.1:9999"\r}\r',
        b'{\r\n  // existing override\r\n  "github.copilot.advanced.debug.overrideProxyUrl": "http://127.0.0.1:9999"\r\n}\r\n',
    ],
    ids=["bare-cr-after-comment", "cr-only-after-comment", "crlf-after-comment"],
)
def test_configure_refuses_active_override_after_line_comment_with_any_line_ending(
    tmp_path: Path, original: bytes
) -> None:
    """Line comments end at CR, LF, or CRLF, so an override on the next line is still refused."""
    path = tmp_path / "settings.json"
    path.write_bytes(original)

    with pytest.raises(
        click.ClickException, match="already configures a Copilot endpoint override"
    ):
        configure_vscode_proxy_settings(path, "http://127.0.0.1:8787")

    assert path.read_bytes() == original


def test_configure_and_remove_handle_line_comment_before_bare_cr_closing_brace(
    tmp_path: Path,
) -> None:
    """_code_end must stop a // comment at bare CR so the closing brace is still found."""
    path = tmp_path / "settings.json"
    original = b'{\n  "editor.tabSize": 2\n  // comment\r}\n'
    path.write_bytes(original)

    assert configure_vscode_proxy_settings(path, "http://127.0.0.1:8787") == "added"
    assert remove_vscode_proxy_settings(path) is True
    assert path.read_bytes() == original


def test_unrouted_profiles_without_vscode_state(tmp_path: Path) -> None:
    assert unrouted_vscode_profiles(tmp_path) == []
