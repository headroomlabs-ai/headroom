"""Tests for headroom.fsutil — encoding- and newline-safe text I/O (#733)."""

from __future__ import annotations

import os
import stat

import pytest

from headroom import fsutil


def test_write_text_does_not_double_existing_crlf(tmp_path):
    """A string containing \\r\\n must be written verbatim, never as \\r\\r\\n."""
    p = tmp_path / "config.toml"
    fsutil.write_text(p, 'model = "gpt-5"\r\nport = 8787\r\n')
    raw = p.read_bytes()
    assert b"\r\r\n" not in raw
    assert raw == b'model = "gpt-5"\r\nport = 8787\r\n'


def test_write_text_does_not_translate_lf(tmp_path):
    """\\n must stay \\n on every platform (no \\r\\n rewrite)."""
    p = tmp_path / "hook.sh"
    fsutil.write_text(p, "#!/bin/sh\necho hi\n")
    assert p.read_bytes() == b"#!/bin/sh\necho hi\n"


def test_read_text_normalises_crlf(tmp_path):
    """read_text returns universal-newline (\\n) text, so a round trip can't double CRLF."""
    p = tmp_path / "config.toml"
    p.write_bytes(b"a = 1\r\nb = 2\r\n")
    text = fsutil.read_text(p)
    assert text == "a = 1\nb = 2\n"
    fsutil.write_text(p, text)
    assert b"\r" not in p.read_bytes()


def test_read_text_roundtrips_utf8_non_ascii(tmp_path):
    p = tmp_path / "config.toml"
    fsutil.write_text(p, 'project = "比赛/机器人"\n')
    assert fsutil.read_text(p) == 'project = "比赛/机器人"\n'


def test_write_text_leaves_original_intact_when_write_fails(tmp_path, monkeypatch):
    """A failed write must leave the previous file whole, not truncated.

    ``open(path, "w")`` truncates to zero bytes before the new content lands, so
    a crash mid-write used to leave users with a half-written ~/.claude.json.
    """
    p = tmp_path / "settings.json"
    fsutil.write_text(p, '{"permissions": {"allow": ["Bash"]}}\n')

    def boom(src, dst):
        raise OSError("no space left on device")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        fsutil.write_text(p, '{"hooks": {}}\n')

    assert p.read_text() == '{"permissions": {"allow": ["Bash"]}}\n'
    # No .tmp litter left behind in the config directory.
    assert [f.name for f in tmp_path.iterdir()] == ["settings.json"]


def test_write_text_follows_symlink_instead_of_replacing_it(tmp_path):
    """Dotfile managers symlink these configs; os.replace would clobber the link."""
    real = tmp_path / "real.json"
    real.write_text("{}\n")
    link = tmp_path / "settings.json"
    link.symlink_to(real)

    fsutil.write_text(link, '{"env": {}}\n')

    assert link.is_symlink()
    assert real.read_text() == '{"env": {}}\n'


def test_write_text_preserves_existing_mode(tmp_path):
    """mkstemp creates 0600 — an existing 0644 config must not be silently tightened."""
    p = tmp_path / "settings.json"
    p.write_text("{}\n")
    p.chmod(0o644)
    fsutil.write_text(p, '{"a": 1}\n')
    assert stat.S_IMODE(p.stat().st_mode) == 0o644


def test_read_text_falls_back_to_locale_encoding(tmp_path, monkeypatch):
    """A file a tool wrote in the locale encoding (e.g. GBK) still decodes."""
    monkeypatch.setattr(fsutil.locale, "getpreferredencoding", lambda *_: "gbk")
    p = tmp_path / "config.toml"
    p.write_bytes('path = "模型"\n'.encode("gbk"))  # not valid UTF-8
    assert fsutil.read_text(p) == 'path = "模型"\n'


def test_read_text_replace_fallback_never_raises(tmp_path, monkeypatch):
    """When neither UTF-8 nor the locale encoding decodes, fall back to replace."""
    monkeypatch.setattr(fsutil.locale, "getpreferredencoding", lambda *_: "ascii")
    p = tmp_path / "config.toml"
    p.write_bytes(b"\xff\xfe bad bytes")
    # Must not raise; returns *something* decodable.
    assert isinstance(fsutil.read_text(p), str)


def test_read_text_missing_returns_default(tmp_path):
    p = tmp_path / "nope.toml"
    assert fsutil.read_text(p, default="") == ""


def test_read_text_missing_raises_without_default(tmp_path):
    with pytest.raises(OSError):
        fsutil.read_text(tmp_path / "nope.toml")


def test_append_text_preserves_endings(tmp_path):
    p = tmp_path / "AGENTS.md"
    fsutil.write_text(p, "line1\n")
    fsutil.append_text(p, "line2\n")
    assert p.read_bytes() == b"line1\nline2\n"


def _symlink_or_skip(target, link, *, target_is_directory: bool = False):
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create symlink fixture here: {exc}")


def test_write_text_without_follow_refuses_symlink_target(tmp_path):
    real = tmp_path / "real.json"
    real.write_text("keep\n")
    link = tmp_path / "settings.json"
    _symlink_or_skip(real, link)

    with pytest.raises(OSError, match="symlink"):
        fsutil.write_text(link, '{"env": {}}\n', follow_symlinks=False)

    assert real.read_text() == "keep\n"


def test_write_text_without_follow_writes_normal_file(tmp_path):
    p = tmp_path / "AGENTS.md"
    fsutil.write_text(p, "hello\n", follow_symlinks=False)
    assert p.read_text() == "hello\n"


def test_write_text_root_refuses_symlinked_parent(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / "docs", target_is_directory=True)

    with pytest.raises(OSError, match="symlink"):
        fsutil.write_text(project / "docs" / "LEARNINGS.md", "x\n", root=project)

    assert list(outside.iterdir()) == []


def test_write_text_root_refuses_target_outside_root(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside.txt"

    with pytest.raises(OSError, match="outside"):
        fsutil.write_text(outside, "x\n", root=project)

    assert not outside.exists()


def test_write_text_root_refuses_symlink_inside_root(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    real = project / "real.md"
    real.write_text("keep\n")
    link = project / "AGENTS.md"
    _symlink_or_skip(real, link)

    with pytest.raises(OSError, match="symlink"):
        fsutil.write_text(link, "x\n", root=project)

    assert real.read_text() == "keep\n"


def test_write_text_root_writes_normal_project_file(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    target = project / "CLAUDE.local.md"
    fsutil.write_text(target, "line1\n", follow_symlinks=False, root=project)
    fsutil.append_text(target, "line2\n", follow_symlinks=False, root=project)
    assert target.read_text() == "line1\nline2\n"


def test_append_text_without_follow_refuses_symlink_target(tmp_path):
    real = tmp_path / "real.md"
    real.write_text("keep\n")
    link = tmp_path / "AGENTS.md"
    _symlink_or_skip(real, link)

    with pytest.raises(OSError, match="symlink"):
        fsutil.append_text(link, "more\n", follow_symlinks=False)

    assert real.read_text() == "keep\n"


def test_append_text_root_refuses_symlinked_parent(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / "docs", target_is_directory=True)

    with pytest.raises(OSError, match="symlink"):
        fsutil.append_text(project / "docs" / "AGENTS.md", "x\n", root=project)

    assert list(outside.iterdir()) == []


def test_write_text_root_allows_symlinked_root(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    _symlink_or_skip(real, link, target_is_directory=True)

    fsutil.write_text(link / "AGENTS.md", "x\n", root=link)

    assert (real / "AGENTS.md").read_text() == "x\n"


def test_write_text_refuses_link_dotdot_escape(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / "link", target_is_directory=True)

    with pytest.raises(OSError, match="symlink|outside"):
        fsutil.write_text(project / "link" / ".." / "AGENTS.md", "x\n", root=project)

    assert not (outside / "AGENTS.md").exists()
    assert not (tmp_path / "AGENTS.md").exists()


def test_append_text_refuses_link_dotdot_escape(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / "link", target_is_directory=True)

    with pytest.raises(OSError, match="symlink|outside"):
        fsutil.append_text(project / "link" / ".." / "AGENTS.md", "x\n", root=project)

    assert not (outside / "AGENTS.md").exists()
    assert not (tmp_path / "AGENTS.md").exists()


def test_nearest_existing_dir_resolves_top_level_platform_link(tmp_path):
    path = "/tmp/headroom-missing-dir-for-test"
    if os.name != "posix" or not os.path.exists("/tmp"):
        pytest.skip("POSIX /tmp only")
    result = fsutil.nearest_existing_dir(path)
    assert result.is_dir()


def test_nearest_existing_dir_refuses_symlinked_ancestor(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / "link", target_is_directory=True)

    with pytest.raises(OSError, match="symlink"):
        fsutil.nearest_existing_dir(project / "link" / "missing")


def test_makedirs_confined_refuses_symlinked_dir(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / "docs", target_is_directory=True)

    with pytest.raises(OSError, match="symlink"):
        fsutil.makedirs_confined(project / "docs" / "nested", root=project)

    assert list(outside.iterdir()) == []


def test_makedirs_confined_creates_normal_nested_dir(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    created = fsutil.makedirs_confined(project / ".headroom" / "nested", root=project)

    assert created.is_dir()
    assert (project / ".headroom" / "nested").is_dir()


def test_write_text_non_dirfd_fallback_is_symlink_safe(tmp_path, monkeypatch):
    monkeypatch.setattr(fsutil, "_dirfd_supported", lambda: False)
    project = tmp_path / "project"
    project.mkdir()
    fsutil.write_text(project / "AGENTS.md", "ok\n", follow_symlinks=False, root=project)
    assert (project / "AGENTS.md").read_text() == "ok\n"

    outside = tmp_path / "outside.md"
    outside.write_text("keep\n")
    _symlink_or_skip(outside, project / "CLAUDE.local.md")
    with pytest.raises(OSError, match="symlink"):
        fsutil.write_text(project / "CLAUDE.local.md", "x\n", root=project)
    assert outside.read_text() == "keep\n"

    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    _symlink_or_skip(outside_dir, project / "docs", target_is_directory=True)
    with pytest.raises(OSError, match="symlink"):
        fsutil.write_text(project / "docs" / "LEARNINGS.md", "x\n", root=project)
    assert list(outside_dir.iterdir()) == []
